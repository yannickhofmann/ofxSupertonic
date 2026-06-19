/*
 * ofxSupertonic
 *
 * Copyright (c) 2026 Yannick Hofmann
 * <contact@yannickhofmann.de>
 *
 * BSD Simplified License.
 * For information on usage and redistribution, and for a DISCLAIMER OF ALL
 * WARRANTIES, see the file, "LICENSE.txt," in this distribution.
 */

 #include "ofxSupertonicCore.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
	#ifndef NOMINMAX
		#define NOMINMAX
	#endif
	#ifndef WIN32_LEAN_AND_MEAN
		#define WIN32_LEAN_AND_MEAN
	#endif
	#include <windows.h>
#endif

namespace ofxSupertonicCore {

using json = nlohmann::json;

const std::vector<std::string> kAvailableLangs = {"en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na"};

namespace {

// ONNX tensors reference external memory, so these buffers must survive each Run() call.
std::vector<std::vector<float>> gTensorBuffersFloat;
std::vector<std::vector<int64_t>> gTensorBuffersInt64;

std::string trim(const std::string & str) {
	size_t start = 0;
	while (start < str.size() && std::isspace(static_cast<unsigned char>(str[start])) != 0) {
		++start;
	}

	size_t end = str.size();
	while (end > start && std::isspace(static_cast<unsigned char>(str[end - 1])) != 0) {
		--end;
	}

	return str.substr(start, end - start);
}

std::vector<int64_t> loadJsonInt64(const std::string & filePath) {
	std::ifstream file(filePath);
	if (!file.is_open()) {
		throw std::runtime_error("Failed to open file: " + filePath);
	}

	json j;
	file >> j;
	return j.get<std::vector<int64_t>>();
}

std::vector<std::vector<std::vector<float>>> lengthToMask(const std::vector<int64_t> & lengths, int maxLen = -1) {
	if (lengths.empty()) {
		return {};
	}

	if (maxLen < 0) {
		maxLen = static_cast<int>(*std::max_element(lengths.begin(), lengths.end()));
	}

	std::vector<std::vector<std::vector<float>>> mask;
	mask.reserve(lengths.size());
	for (const auto len : lengths) {
		std::vector<std::vector<float>> batchMask(1);
		batchMask[0].resize(maxLen);
		for (int i = 0; i < maxLen; ++i) {
			batchMask[0][i] = (i < len) ? 1.0f : 0.0f;
		}
		mask.push_back(std::move(batchMask));
	}
	return mask;
}

std::vector<std::vector<std::vector<float>>> getLatentMask(const std::vector<int64_t> & wavLengths,
	int baseChunkSize,
	int chunkCompressFactor) {
	const int latentSize = baseChunkSize * chunkCompressFactor;
	std::vector<int64_t> latentLengths;
	latentLengths.reserve(wavLengths.size());
	for (const auto len : wavLengths) {
		latentLengths.push_back((len + latentSize - 1) / latentSize);
	}
	return lengthToMask(latentLengths);
}

Ort::Value arrayToTensor(Ort::MemoryInfo & memoryInfo,
	const std::vector<std::vector<std::vector<float>>> & array,
	const std::vector<int64_t> & dims) {
	std::vector<float> flat;
	for (const auto & batch : array) {
		for (const auto & row : batch) {
			flat.insert(flat.end(), row.begin(), row.end());
		}
	}

	gTensorBuffersFloat.push_back(std::move(flat));
	auto & buffer = gTensorBuffersFloat.back();

	return Ort::Value::CreateTensor<float>(
		memoryInfo,
		buffer.data(),
		buffer.size(),
		dims.data(),
		dims.size());
}

Ort::Value intArrayToTensor(Ort::MemoryInfo & memoryInfo,
	const std::vector<std::vector<int64_t>> & array,
	const std::vector<int64_t> & dims) {
	std::vector<int64_t> flat;
	for (const auto & row : array) {
		flat.insert(flat.end(), row.begin(), row.end());
	}

	gTensorBuffersInt64.push_back(std::move(flat));
	auto & buffer = gTensorBuffersInt64.back();

	return Ort::Value::CreateTensor<int64_t>(
		memoryInfo,
		buffer.data(),
		buffer.size(),
		dims.data(),
		dims.size());
}

std::unique_ptr<Ort::Session> loadOnnx(Ort::Env & env,
	const std::string & onnxPath,
	const Ort::SessionOptions & opts) {
#ifdef _WIN32
	const int sizeNeeded = MultiByteToWideChar(
		CP_UTF8,
		0,
		onnxPath.c_str(),
		-1,
		nullptr,
		0);

	if (sizeNeeded <= 0) {
		throw std::runtime_error("Failed to convert ONNX path to UTF-16: " + onnxPath);
	}

	std::wstring widePath(static_cast<size_t>(sizeNeeded - 1), L'\0');

	const int converted = MultiByteToWideChar(
		CP_UTF8,
		0,
		onnxPath.c_str(),
		-1,
		widePath.data(),
		sizeNeeded);

	if (converted <= 0) {
		throw std::runtime_error("Failed to convert ONNX path to UTF-16: " + onnxPath);
	}

	return std::make_unique<Ort::Session>(env, widePath.c_str(), opts);
#else
	return std::make_unique<Ort::Session>(env, onnxPath.c_str(), opts);
#endif
}

// Keep model inputs bounded while preferring paragraph and sentence boundaries.
std::vector<std::string> chunkText(const std::string & text, int maxLen = 300) {
	std::vector<std::string> chunks;

	std::regex paragraphRegex(R"(\n\s*\n+)");
	std::sregex_token_iterator iter(text.begin(), text.end(), paragraphRegex, -1);
	std::sregex_token_iterator end;

	std::vector<std::string> paragraphs;
	for (; iter != end; ++iter) {
		const std::string para = trim(*iter);
		if (!para.empty()) {
			paragraphs.push_back(para);
		}
	}

	std::regex sentenceRegex(R"([.!?]\s+)");
	for (const auto & paragraph : paragraphs) {
		std::sregex_token_iterator sentIter(paragraph.begin(), paragraph.end(), sentenceRegex, -1);
		std::sregex_token_iterator sentEnd;

		std::vector<std::string> sentences;
		for (; sentIter != sentEnd; ++sentIter) {
			const std::string sentence = trim(*sentIter);
			if (!sentence.empty()) {
				sentences.push_back(sentence);
			}
		}

		std::string currentChunk;
		for (const auto & sentence : sentences) {
			if (static_cast<int>(currentChunk.length() + sentence.length() + 1) <= maxLen) {
				if (!currentChunk.empty()) {
					currentChunk += " ";
				}
				currentChunk += sentence;
			} else {
				if (!currentChunk.empty()) {
					chunks.push_back(trim(currentChunk));
				}
				currentChunk = sentence;
			}
		}

		if (!currentChunk.empty()) {
			chunks.push_back(trim(currentChunk));
		}
	}

	if (chunks.empty()) {
		chunks.push_back(trim(text));
	}

	return chunks;
}

// Decomposition keeps composed Hangul and accented Latin text compatible with the indexer.
static const uint32_t kHangulSBase = 0xAC00;
static const uint32_t kHangulLBase = 0x1100;
static const uint32_t kHangulVBase = 0x1161;
static const uint32_t kHangulTBase = 0x11A7;
static const int kHangulLCount = 19;
static const int kHangulVCount = 21;
static const int kHangulTCount = 28;
static const int kHangulNCount = kHangulVCount * kHangulTCount;
static const int kHangulSCount = kHangulLCount * kHangulNCount;

const std::unordered_map<uint32_t, std::vector<uint16_t>> kLatinDecompositions = {
	{ 0x00C1, { 0x0041, 0x0301 } },
	{ 0x00C9, { 0x0045, 0x0301 } },
	{ 0x00CD, { 0x0049, 0x0301 } },
	{ 0x00D3, { 0x004F, 0x0301 } },
	{ 0x00DA, { 0x0055, 0x0301 } },
	{ 0x00E1, { 0x0061, 0x0301 } },
	{ 0x00E9, { 0x0065, 0x0301 } },
	{ 0x00ED, { 0x0069, 0x0301 } },
	{ 0x00F3, { 0x006F, 0x0301 } },
	{ 0x00FA, { 0x0075, 0x0301 } },
	{ 0x00C0, { 0x0041, 0x0300 } },
	{ 0x00C8, { 0x0045, 0x0300 } },
	{ 0x00CC, { 0x0049, 0x0300 } },
	{ 0x00D2, { 0x004F, 0x0300 } },
	{ 0x00D9, { 0x0055, 0x0300 } },
	{ 0x00E0, { 0x0061, 0x0300 } },
	{ 0x00E8, { 0x0065, 0x0300 } },
	{ 0x00EC, { 0x0069, 0x0300 } },
	{ 0x00F2, { 0x006F, 0x0300 } },
	{ 0x00F9, { 0x0075, 0x0300 } },
	{ 0x00C2, { 0x0041, 0x0302 } },
	{ 0x00CA, { 0x0045, 0x0302 } },
	{ 0x00CE, { 0x0049, 0x0302 } },
	{ 0x00D4, { 0x004F, 0x0302 } },
	{ 0x00DB, { 0x0055, 0x0302 } },
	{ 0x00E2, { 0x0061, 0x0302 } },
	{ 0x00EA, { 0x0065, 0x0302 } },
	{ 0x00EE, { 0x0069, 0x0302 } },
	{ 0x00F4, { 0x006F, 0x0302 } },
	{ 0x00FB, { 0x0075, 0x0302 } },
	{ 0x00C3, { 0x0041, 0x0303 } },
	{ 0x00D1, { 0x004E, 0x0303 } },
	{ 0x00D5, { 0x004F, 0x0303 } },
	{ 0x00E3, { 0x0061, 0x0303 } },
	{ 0x00F1, { 0x006E, 0x0303 } },
	{ 0x00F5, { 0x006F, 0x0303 } },
	{ 0x00C4, { 0x0041, 0x0308 } },
	{ 0x00CB, { 0x0045, 0x0308 } },
	{ 0x00CF, { 0x0049, 0x0308 } },
	{ 0x00D6, { 0x004F, 0x0308 } },
	{ 0x00DC, { 0x0055, 0x0308 } },
	{ 0x00E4, { 0x0061, 0x0308 } },
	{ 0x00EB, { 0x0065, 0x0308 } },
	{ 0x00EF, { 0x0069, 0x0308 } },
	{ 0x00F6, { 0x006F, 0x0308 } },
	{ 0x00FC, { 0x0075, 0x0308 } },
	{ 0x00C7, { 0x0043, 0x0327 } },
	{ 0x00E7, { 0x0063, 0x0327 } },
};

void decomposeCharacter(uint32_t codepoint, std::vector<uint16_t> & output) {
	if (codepoint >= kHangulSBase && codepoint < kHangulSBase + kHangulSCount) {
		const uint32_t sIndex = codepoint - kHangulSBase;
		const uint32_t lIndex = sIndex / kHangulNCount;
		const uint32_t vIndex = (sIndex % kHangulNCount) / kHangulTCount;
		const uint32_t tIndex = sIndex % kHangulTCount;

		output.push_back(static_cast<uint16_t>(kHangulLBase + lIndex));
		output.push_back(static_cast<uint16_t>(kHangulVBase + vIndex));
		if (tIndex > 0) {
			output.push_back(static_cast<uint16_t>(kHangulTBase + tIndex));
		}
		return;
	}

	const auto it = kLatinDecompositions.find(codepoint);
	if (it != kLatinDecompositions.end()) {
		output.insert(output.end(), it->second.begin(), it->second.end());
		return;
	}

	output.push_back(static_cast<uint16_t>(codepoint & 0xFFFF));
}

} // namespace

//--------------------------------------------------------------
UnicodeProcessor::UnicodeProcessor(const std::string & unicodeIndexerJsonPath)
	: indexer_(loadJsonInt64(unicodeIndexerJsonPath)) { }

//--------------------------------------------------------------
std::string UnicodeProcessor::preprocessText(const std::string & text, const std::string & lang) {
	// Normalize punctuation, remove unsupported symbols, and add the language tag.
	std::string result = text;

	struct Replacement {
		const char * from;
		const char * to;
	};

	const Replacement replacements[] = {
		{ "–", "-" }, { "‑", "-" }, { "—", "-" }, { "_", " " },
		{ "“", "\"" }, { "”", "\"" }, { "‘", "'" }, { "’", "'" },
		{ "´", "'" }, { "`", "'" }, { "[", " " }, { "]", " " }, { "|", " " }, { "/", " " },
		{ "#", " " }, { "→", " " }, { "←", " " }
	};

	for (const auto & repl : replacements) {
		size_t pos = 0;
		while ((pos = result.find(repl.from, pos)) != std::string::npos) {
			result.replace(pos, std::strlen(repl.from), repl.to);
			pos += std::strlen(repl.to);
		}
	}

	std::regex emojiPattern("[\xF0][\x9F][\x80-\xBF][\x80-\xBF]");
	result = std::regex_replace(result, emojiPattern, "");

	const char * specialSymbols[] = { "♥", "☆", "♡", "©", "\\" };
	for (const char * symbol : specialSymbols) {
		size_t pos = 0;
		while ((pos = result.find(symbol, pos)) != std::string::npos) {
			result.erase(pos, std::strlen(symbol));
		}
	}

	const Replacement exprReplacements[] = {
		{ "@", " at " }, { "e.g.,", "for example, " }, { "i.e.,", "that is, " }
	};
	for (const auto & repl : exprReplacements) {
		size_t pos = 0;
		while ((pos = result.find(repl.from, pos)) != std::string::npos) {
			result.replace(pos, std::strlen(repl.from), repl.to);
			pos += std::strlen(repl.to);
		}
	}

	result = std::regex_replace(result, std::regex(" ,"), ",");
	result = std::regex_replace(result, std::regex(" \\."), ".");
	result = std::regex_replace(result, std::regex(" !"), "!");
	result = std::regex_replace(result, std::regex(" \\?"), "?");
	result = std::regex_replace(result, std::regex(" ;"), ";");
	result = std::regex_replace(result, std::regex(" :"), ":");
	result = std::regex_replace(result, std::regex(" '"), "'");

	while (result.find("\"\"") != std::string::npos) {
		result.replace(result.find("\"\""), 2, "\"");
	}
	while (result.find("''") != std::string::npos) {
		result.replace(result.find("''"), 2, "'");
	}
	while (result.find("``") != std::string::npos) {
		result.replace(result.find("``"), 2, "`");
	}

	result = std::regex_replace(result, std::regex("\\s+"), " ");
	result = trim(result);

	if (!result.empty()) {
		const char lastChar = result.back();
		bool endsWithPunct = lastChar == '.' || lastChar == '!' || lastChar == '?' || lastChar == ';' || lastChar == ':' || lastChar == ',' || lastChar == '\'' || lastChar == '"' || lastChar == ')' || lastChar == ']' || lastChar == '}' || lastChar == '>';

		if (!endsWithPunct && result.size() >= 3) {
			const std::string lastThree = result.substr(result.size() - 3);
			if (lastThree == "…" || lastThree == "。" || lastThree == "」" || lastThree == "』" || lastThree == "】" || lastThree == "〉" || lastThree == "》" || lastThree == "›" || lastThree == "»" || lastThree == "“" || lastThree == "”" || lastThree == "‘" || lastThree == "’") {
				endsWithPunct = true;
			}
		}

		if (!endsWithPunct) {
			result += ".";
		}
	}

	if (std::find(kAvailableLangs.begin(), kAvailableLangs.end(), lang) == kAvailableLangs.end()) {
		throw std::runtime_error("Invalid language: " + lang + ". Available: en, ko, es, pt, fr");
	}

	return "<" + lang + ">" + result + "</" + lang + ">";
}

//--------------------------------------------------------------
std::vector<uint16_t> UnicodeProcessor::textToUnicodeValues(const std::string & text) {
	// Decode UTF-8 into Unicode code points before model-specific decomposition.
	std::vector<uint16_t> unicodeValues;
	size_t i = 0;

	while (i < text.size()) {
		uint32_t codepoint = 0;
		const unsigned char c = static_cast<unsigned char>(text[i]);

		if ((c & 0x80) == 0) {
			codepoint = c;
			i += 1;
		} else if ((c & 0xE0) == 0xC0 && i + 1 < text.size()) {
			codepoint = (c & 0x1F) << 6;
			codepoint |= (static_cast<unsigned char>(text[i + 1]) & 0x3F);
			i += 2;
		} else if ((c & 0xF0) == 0xE0 && i + 2 < text.size()) {
			codepoint = (c & 0x0F) << 12;
			codepoint |= (static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6;
			codepoint |= (static_cast<unsigned char>(text[i + 2]) & 0x3F);
			i += 3;
		} else if ((c & 0xF8) == 0xF0 && i + 3 < text.size()) {
			codepoint = (c & 0x07) << 18;
			codepoint |= (static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12;
			codepoint |= (static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6;
			codepoint |= (static_cast<unsigned char>(text[i + 3]) & 0x3F);
			i += 4;
		} else {
			i += 1;
			continue;
		}

		decomposeCharacter(codepoint, unicodeValues);
	}

	return unicodeValues;
}

//--------------------------------------------------------------
std::vector<std::vector<std::vector<float>>> UnicodeProcessor::getTextMask(
	const std::vector<int64_t> & textIdsLengths) {
	return lengthToMask(textIdsLengths);
}

//--------------------------------------------------------------
void UnicodeProcessor::process(const std::vector<std::string> & textList,
	const std::vector<std::string> & langList,
	std::vector<std::vector<int64_t>> & textIds,
	std::vector<std::vector<std::vector<float>>> & textMask) {
	// Normalize each text, map it to token IDs, then pad the batch to one length.
	std::vector<std::string> processedTexts;
	processedTexts.reserve(textList.size());
	for (size_t i = 0; i < textList.size(); ++i) {
		processedTexts.push_back(preprocessText(textList[i], langList[i]));
	}

	std::vector<std::vector<uint16_t>> allUnicodeValues;
	std::vector<int64_t> textIdLengths;
	allUnicodeValues.reserve(processedTexts.size());
	textIdLengths.reserve(processedTexts.size());

	for (const auto & text : processedTexts) {
		auto unicodeValues = textToUnicodeValues(text);
		textIdLengths.push_back(static_cast<int64_t>(unicodeValues.size()));
		allUnicodeValues.push_back(std::move(unicodeValues));
	}

	const int64_t maxLen = *std::max_element(textIdLengths.begin(), textIdLengths.end());
	textIds.assign(textList.size(), std::vector<int64_t>(maxLen, 0));

	for (size_t i = 0; i < allUnicodeValues.size(); ++i) {
		for (size_t j = 0; j < allUnicodeValues[i].size(); ++j) {
			if (allUnicodeValues[i][j] < indexer_.size()) {
				textIds[i][j] = indexer_[allUnicodeValues[i][j]];
			}
		}
	}

	textMask = getTextMask(textIdLengths);
}

//--------------------------------------------------------------
Style::Style(const std::vector<float> & ttlData,
	const std::vector<int64_t> & ttlShape,
	const std::vector<float> & dpData,
	const std::vector<int64_t> & dpShape)
	: ttlData_(ttlData)
	, dpData_(dpData)
	, ttlShape_(ttlShape)
	, dpShape_(dpShape) { }

//--------------------------------------------------------------
TextToSpeech::TextToSpeech(const Config & cfgs,
	UnicodeProcessor * textProcessor,
	Ort::Session * dpOrt,
	Ort::Session * textEncOrt,
	Ort::Session * vectorEstOrt,
	Ort::Session * vocoderOrt)
	: cfgs_(cfgs)
	, textProcessor_(textProcessor)
	, dpOrt_(dpOrt)
	, textEncOrt_(textEncOrt)
	, vectorEstOrt_(vectorEstOrt)
	, vocoderOrt_(vocoderOrt)
	, sampleRate_(cfgs.ae.sample_rate)
	, baseChunkSize_(cfgs.ae.base_chunk_size)
	, chunkCompressFactor_(cfgs.ttl.chunk_compress_factor)
	, latentDim_(cfgs.ttl.latent_dim) { }

//--------------------------------------------------------------
void TextToSpeech::sampleNoisyLatent(const std::vector<float> & duration,
	std::vector<std::vector<std::vector<float>>> & noisyLatent,
	std::vector<std::vector<std::vector<float>>> & latentMask) {
	// Start from masked Gaussian noise sized to the predicted audio duration.
	const int batchSize = static_cast<int>(duration.size());
	const float wavLenMax = *std::max_element(duration.begin(), duration.end()) * static_cast<float>(sampleRate_);

	std::vector<int64_t> wavLengths;
	wavLengths.reserve(duration.size());
	for (const auto dur : duration) {
		wavLengths.push_back(static_cast<int64_t>(dur * static_cast<float>(sampleRate_)));
	}

	const int chunkSize = baseChunkSize_ * chunkCompressFactor_;
	const int latentLen = static_cast<int>((wavLenMax + chunkSize - 1) / chunkSize);
	const int expandedLatentDim = latentDim_ * chunkCompressFactor_;

	std::random_device rd;
	std::mt19937 gen(rd());
	std::normal_distribution<float> dist(0.0f, 1.0f);

	noisyLatent.resize(batchSize);
	for (int b = 0; b < batchSize; ++b) {
		noisyLatent[b].resize(expandedLatentDim);
		for (int d = 0; d < expandedLatentDim; ++d) {
			noisyLatent[b][d].resize(latentLen);
			for (int t = 0; t < latentLen; ++t) {
				noisyLatent[b][d][t] = dist(gen);
			}
		}
	}

	latentMask = getLatentMask(wavLengths, baseChunkSize_, chunkCompressFactor_);
	for (int b = 0; b < batchSize; ++b) {
		for (int d = 0; d < expandedLatentDim; ++d) {
			for (size_t t = 0; t < noisyLatent[b][d].size(); ++t) {
				noisyLatent[b][d][t] *= latentMask[b][0][t];
			}
		}
	}
}

//--------------------------------------------------------------
TextToSpeech::SynthesisResult TextToSpeech::infer(Ort::MemoryInfo & memoryInfo,
	const std::vector<std::string> & textList,
	const std::vector<std::string> & langList,
	const Style & style,
	int totalStep,
	float speed) {
	const int batchSize = static_cast<int>(textList.size());
	if (style.getTtlShape().empty() || style.getDpShape().empty()) {
		throw std::runtime_error("Voice style is empty.");
	}
	if (batchSize != style.getTtlShape()[0]) {
		throw std::runtime_error("Number of texts must match number of style vectors.");
	}

	std::vector<std::vector<int64_t>> textIds;
	std::vector<std::vector<std::vector<float>>> textMask;
	// Convert text into the padded IDs and mask expected by the models.
	textProcessor_->process(textList, langList, textIds, textMask);

	const std::vector<int64_t> textIdsShape = { batchSize, static_cast<int64_t>(textIds[0].size()) };
	const std::vector<int64_t> textMaskShape = { batchSize, 1, static_cast<int64_t>(textMask[0][0].size()) };

	auto textIdsTensor = intArrayToTensor(memoryInfo, textIds, textIdsShape);
	auto textMaskTensor = arrayToTensor(memoryInfo, textMask, textMaskShape);

	auto styleTtlTensor = Ort::Value::CreateTensor<float>(
		memoryInfo,
		const_cast<float *>(style.getTtlData().data()),
		style.getTtlData().size(),
		style.getTtlShape().data(),
		style.getTtlShape().size());

	auto styleDpTensor = Ort::Value::CreateTensor<float>(
		memoryInfo,
		const_cast<float *>(style.getDpData().data()),
		style.getDpData().size(),
		style.getDpShape().data(),
		style.getDpShape().size());

	// The duration predictor estimates the output length; speed scales that estimate.
	const char * dpInputNames[] = { "text_ids", "style_dp", "text_mask" };
	const char * dpOutputNames[] = { "duration" };
	std::vector<Ort::Value> dpInputs;
	dpInputs.push_back(std::move(textIdsTensor));
	dpInputs.push_back(std::move(styleDpTensor));
	dpInputs.push_back(std::move(textMaskTensor));

	auto dpOutputs = dpOrt_->Run(Ort::RunOptions { nullptr },
		dpInputNames,
		dpInputs.data(),
		dpInputs.size(),
		dpOutputNames,
		1);

	auto * durData = dpOutputs[0].GetTensorMutableData<float>();
	std::vector<float> duration(durData, durData + batchSize);
	for (auto & dur : duration) {
		dur /= speed;
	}

	textIdsTensor = intArrayToTensor(memoryInfo, textIds, textIdsShape);
	textMaskTensor = arrayToTensor(memoryInfo, textMask, textMaskShape);
	styleTtlTensor = Ort::Value::CreateTensor<float>(
		memoryInfo,
		const_cast<float *>(style.getTtlData().data()),
		style.getTtlData().size(),
		style.getTtlShape().data(),
		style.getTtlShape().size());

	// The text encoder combines token IDs with the selected voice style.
	const char * textEncInputNames[] = { "text_ids", "style_ttl", "text_mask" };
	const char * textEncOutputNames[] = { "text_emb" };
	std::vector<Ort::Value> textEncInputs;
	textEncInputs.push_back(std::move(textIdsTensor));
	textEncInputs.push_back(std::move(styleTtlTensor));
	textEncInputs.push_back(std::move(textMaskTensor));

	auto textEncOutputs = textEncOrt_->Run(Ort::RunOptions { nullptr },
		textEncInputNames,
		textEncInputs.data(),
		textEncInputs.size(),
		textEncOutputNames,
		1);

	// Create the initial noisy latent representation for the predicted duration.
	std::vector<std::vector<std::vector<float>>> xt;
	std::vector<std::vector<std::vector<float>>> latentMask;
	sampleNoisyLatent(duration, xt, latentMask);

	const std::vector<int64_t> latentShape = {
		batchSize,
		static_cast<int64_t>(xt[0].size()),
		static_cast<int64_t>(xt[0][0].size())
	};
	const std::vector<int64_t> latentMaskShape = {
		batchSize,
		1,
		static_cast<int64_t>(latentMask[0][0].size())
	};
	std::vector<float> totalStepVec(batchSize, static_cast<float>(totalStep));
	const std::vector<int64_t> stepShape = { batchSize };

	auto textEmbInfo = textEncOutputs[0].GetTensorTypeAndShapeInfo();
	auto textEmbShape = textEmbInfo.GetShape();
	const size_t textEmbSize = textEmbInfo.GetElementCount();
	auto * textEmbData = textEncOutputs[0].GetTensorMutableData<float>();
	std::vector<float> textEmbVec(textEmbData, textEmbData + textEmbSize);

	// Refine the latent representation over the requested number of denoising steps.
	for (int step = 0; step < totalStep; ++step) {
		std::vector<float> currentStepVec(batchSize, static_cast<float>(step));

		textMaskTensor = arrayToTensor(memoryInfo, textMask, textMaskShape);
		auto latentMaskTensor = arrayToTensor(memoryInfo, latentMask, latentMaskShape);
		auto noisyLatentTensor = arrayToTensor(memoryInfo, xt, latentShape);
		styleTtlTensor = Ort::Value::CreateTensor<float>(
			memoryInfo,
			const_cast<float *>(style.getTtlData().data()),
			style.getTtlData().size(),
			style.getTtlShape().data(),
			style.getTtlShape().size());
		auto textEmbTensor = Ort::Value::CreateTensor<float>(
			memoryInfo,
			textEmbVec.data(),
			textEmbVec.size(),
			textEmbShape.data(),
			textEmbShape.size());
		auto totalStepTensor = Ort::Value::CreateTensor<float>(
			memoryInfo,
			totalStepVec.data(),
			totalStepVec.size(),
			stepShape.data(),
			stepShape.size());
		auto currentStepTensor = Ort::Value::CreateTensor<float>(
			memoryInfo,
			currentStepVec.data(),
			currentStepVec.size(),
			stepShape.data(),
			stepShape.size());

		const char * vectorEstInputNames[] = {
			"noisy_latent", "text_emb", "style_ttl", "text_mask", "latent_mask", "total_step", "current_step"
		};
		const char * vectorEstOutputNames[] = { "denoised_latent" };

		std::vector<Ort::Value> vectorEstInputs;
		vectorEstInputs.push_back(std::move(noisyLatentTensor));
		vectorEstInputs.push_back(std::move(textEmbTensor));
		vectorEstInputs.push_back(std::move(styleTtlTensor));
		vectorEstInputs.push_back(std::move(textMaskTensor));
		vectorEstInputs.push_back(std::move(latentMaskTensor));
		vectorEstInputs.push_back(std::move(totalStepTensor));
		vectorEstInputs.push_back(std::move(currentStepTensor));

		auto vectorEstOutputs = vectorEstOrt_->Run(Ort::RunOptions { nullptr },
			vectorEstInputNames,
			vectorEstInputs.data(),
			vectorEstInputs.size(),
			vectorEstOutputNames,
			1);

		auto * denoisedData = vectorEstOutputs[0].GetTensorMutableData<float>();
		size_t idx = 0;
		for (int b = 0; b < batchSize; ++b) {
			for (size_t d = 0; d < xt[b].size(); ++d) {
				for (size_t t = 0; t < xt[b][d].size(); ++t) {
					xt[b][d][t] = denoisedData[idx++];
				}
			}
		}
	}

	// The vocoder converts the final latent representation into waveform samples.
	auto latentTensor = arrayToTensor(memoryInfo, xt, latentShape);
	const char * vocoderInputNames[] = { "latent" };
	const char * vocoderOutputNames[] = { "wav_tts" };
	std::vector<Ort::Value> vocoderInputs;
	vocoderInputs.push_back(std::move(latentTensor));

	auto vocoderOutputs = vocoderOrt_->Run(Ort::RunOptions { nullptr },
		vocoderInputNames,
		vocoderInputs.data(),
		vocoderInputs.size(),
		vocoderOutputNames,
		1);

	auto wavInfo = vocoderOutputs[0].GetTensorTypeAndShapeInfo();
	const size_t wavSize = wavInfo.GetElementCount();
	auto * wavData = vocoderOutputs[0].GetTensorMutableData<float>();

	SynthesisResult result;
	result.wav.assign(wavData, wavData + wavSize);
	result.duration = std::move(duration);
	return result;
}

//--------------------------------------------------------------
TextToSpeech::SynthesisResult TextToSpeech::call(Ort::MemoryInfo & memoryInfo,
	const std::string & text,
	const std::string & lang,
	const Style & style,
	int totalStep,
	float speed,
	float silenceDuration) {
	if (style.getTtlShape().empty() || style.getTtlShape()[0] != 1) {
		throw std::runtime_error("Single-speaker synthesis expects exactly one voice style.");
	}

	const int maxLen = (lang == "ko") ? 120 : 300;
	// Long text is synthesized in model-sized chunks.
	const auto textList = chunkText(text, maxLen);

	std::vector<float> wavCat;
	float durationCat = 0.0f;

	// Join chunks with silence to avoid abrupt sentence transitions.
	for (const auto & chunk : textList) {
		auto result = infer(memoryInfo, { chunk }, { lang }, style, totalStep, speed);
		if (wavCat.empty()) {
			wavCat = std::move(result.wav);
			durationCat = result.duration[0];
		} else {
			const int silenceLen = static_cast<int>(silenceDuration * static_cast<float>(sampleRate_));
			wavCat.insert(wavCat.end(), silenceLen, 0.0f);
			wavCat.insert(wavCat.end(), result.wav.begin(), result.wav.end());
			durationCat += result.duration[0] + silenceDuration;
		}
	}

	SynthesisResult finalResult;
	finalResult.wav = std::move(wavCat);
	finalResult.duration = { durationCat };
	return finalResult;
}

//--------------------------------------------------------------
Config loadCfgs(const std::string & onnxDir) {
	const std::string cfgPath = onnxDir + "/tts.json";
	std::ifstream file(cfgPath);
	if (!file.is_open()) {
		throw std::runtime_error("Failed to open config file: " + cfgPath);
	}

	json j;
	file >> j;

	Config cfg;
	cfg.ae.sample_rate = j.at("ae").at("sample_rate").get<int>();
	cfg.ae.base_chunk_size = j.at("ae").at("base_chunk_size").get<int>();
	cfg.ttl.chunk_compress_factor = j.at("ttl").at("chunk_compress_factor").get<int>();
	cfg.ttl.latent_dim = j.at("ttl").at("latent_dim").get<int>();
	return cfg;
}

//--------------------------------------------------------------
std::unique_ptr<UnicodeProcessor> loadTextProcessor(const std::string & onnxDir) {
	return std::make_unique<UnicodeProcessor>(onnxDir + "/unicode_indexer.json");
}

//--------------------------------------------------------------
OnnxModels loadOnnxAll(Ort::Env & env, const std::string & onnxDir, const Ort::SessionOptions & opts) {
	OnnxModels models;
	models.dp = loadOnnx(env, onnxDir + "/duration_predictor.onnx", opts);
	models.textEnc = loadOnnx(env, onnxDir + "/text_encoder.onnx", opts);
	models.vectorEst = loadOnnx(env, onnxDir + "/vector_estimator.onnx", opts);
	models.vocoder = loadOnnx(env, onnxDir + "/vocoder.onnx", opts);
	return models;
}

//--------------------------------------------------------------
Style loadVoiceStyle(const std::string & voiceStylePath) {
	std::ifstream file(voiceStylePath);
	if (!file.is_open()) {
		throw std::runtime_error("Failed to open voice style file: " + voiceStylePath);
	}

	json j;
	file >> j;

	const auto ttlDims = j.at("style_ttl").at("dims").get<std::vector<int64_t>>();
	const auto dpDims = j.at("style_dp").at("dims").get<std::vector<int64_t>>();

	auto ttlNested = j.at("style_ttl").at("data").get<std::vector<std::vector<std::vector<float>>>>();
	auto dpNested = j.at("style_dp").at("data").get<std::vector<std::vector<std::vector<float>>>>();

	std::vector<float> ttlFlat;
	for (const auto & batch : ttlNested) {
		for (const auto & row : batch) {
			ttlFlat.insert(ttlFlat.end(), row.begin(), row.end());
		}
	}

	std::vector<float> dpFlat;
	for (const auto & batch : dpNested) {
		for (const auto & row : batch) {
			dpFlat.insert(dpFlat.end(), row.begin(), row.end());
		}
	}

	return Style(ttlFlat, ttlDims, dpFlat, dpDims);
}

//--------------------------------------------------------------
void writeWavFile(const std::string & filename, const std::vector<float> & audioData, int sampleRate) {
	std::ofstream file(filename, std::ios::binary);
	if (!file.is_open()) {
		throw std::runtime_error("Failed to open file for writing: " + filename);
	}

	// Write a standard mono, 16-bit PCM WAV header followed by clamped samples.
	const int numChannels = 1;
	const int bitsPerSample = 16;
	const int byteRate = sampleRate * numChannels * bitsPerSample / 8;
	const int blockAlign = numChannels * bitsPerSample / 8;
	const int dataSize = static_cast<int>(audioData.size()) * bitsPerSample / 8;

	file.write("RIFF", 4);
	int32_t chunkSize = 36 + dataSize;
	file.write(reinterpret_cast<const char *>(&chunkSize), 4);
	file.write("WAVE", 4);

	file.write("fmt ", 4);
	int32_t fmtChunkSize = 16;
	file.write(reinterpret_cast<const char *>(&fmtChunkSize), 4);
	int16_t audioFormat = 1;
	file.write(reinterpret_cast<const char *>(&audioFormat), 2);
	int16_t numChannels16 = numChannels;
	file.write(reinterpret_cast<const char *>(&numChannels16), 2);
	file.write(reinterpret_cast<const char *>(&sampleRate), 4);
	file.write(reinterpret_cast<const char *>(&byteRate), 4);
	int16_t blockAlign16 = blockAlign;
	file.write(reinterpret_cast<const char *>(&blockAlign16), 2);
	int16_t bitsPerSample16 = bitsPerSample;
	file.write(reinterpret_cast<const char *>(&bitsPerSample16), 2);

	file.write("data", 4);
	file.write(reinterpret_cast<const char *>(&dataSize), 4);
	for (const auto sample : audioData) {
		const float clamped = std::max(-1.0f, std::min(1.0f, sample));
		const int16_t intSample = static_cast<int16_t>(clamped * 32767.0f);
		file.write(reinterpret_cast<const char *>(&intSample), 2);
	}
}

//--------------------------------------------------------------
void clearTensorBuffers() {
	gTensorBuffersFloat.clear();
	gTensorBuffersInt64.clear();
}

} // namespace ofxSupertonicCore
