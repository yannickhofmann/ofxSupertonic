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

 #pragma once

#include "onnxruntime_cxx_api.h"
#include <memory>
#include <string>
#include <vector>

namespace ofxSupertonicCore {

// Language tags understood by the text preprocessor and model.
extern const std::vector<std::string> kAvailableLangs;

// Model dimensions loaded from tts.json.
struct Config {
    struct AEConfig {
        int sample_rate = 24000;
        int base_chunk_size = 0;
    } ae;

    struct TTLConfig {
        int chunk_compress_factor = 0;
        int latent_dim = 0;
    } ttl;
};

// Normalizes UTF-8 text and maps Unicode values to model token IDs.
class UnicodeProcessor {
public:
    explicit UnicodeProcessor(const std::string& unicodeIndexerJsonPath);

    // Produces padded token IDs and a mask that excludes the padding.
    void process(const std::vector<std::string>& textList,
                 const std::vector<std::string>& langList,
                 std::vector<std::vector<int64_t>>& textIds,
                 std::vector<std::vector<std::vector<float>>>& textMask);

private:
    std::vector<int64_t> indexer_;

    std::string preprocessText(const std::string& text, const std::string& lang);
    std::vector<uint16_t> textToUnicodeValues(const std::string& text);
    std::vector<std::vector<std::vector<float>>> getTextMask(const std::vector<int64_t>& textIdsLengths);
};

// Voice embeddings loaded from a voice style JSON file.
class Style {
public:
    Style() = default;
    Style(const std::vector<float>& ttlData,
          const std::vector<int64_t>& ttlShape,
          const std::vector<float>& dpData,
          const std::vector<int64_t>& dpShape);

    const std::vector<float>& getTtlData() const { return ttlData_; }
    const std::vector<float>& getDpData() const { return dpData_; }
    const std::vector<int64_t>& getTtlShape() const { return ttlShape_; }
    const std::vector<int64_t>& getDpShape() const { return dpShape_; }
    bool isValid() const { return !ttlData_.empty() && !dpData_.empty(); }

private:
    std::vector<float> ttlData_;
    std::vector<float> dpData_;
    std::vector<int64_t> ttlShape_;
    std::vector<int64_t> dpShape_;
};

// Owns the four ONNX sessions used by the synthesis pipeline.
struct OnnxModels {
    std::unique_ptr<Ort::Session> dp;
    std::unique_ptr<Ort::Session> textEnc;
    std::unique_ptr<Ort::Session> vectorEst;
    std::unique_ptr<Ort::Session> vocoder;
};

// Runs text preprocessing, model inference, and waveform generation.
class TextToSpeech {
public:
    // Audio samples and their predicted duration in seconds.
    struct SynthesisResult {
        std::vector<float> wav;
        std::vector<float> duration;
    };

    TextToSpeech(const Config& cfgs,
                 UnicodeProcessor* textProcessor,
                 Ort::Session* dpOrt,
                 Ort::Session* textEncOrt,
                 Ort::Session* vectorEstOrt,
                 Ort::Session* vocoderOrt);

    // Splits long text into chunks and joins the generated audio with silence.
    SynthesisResult call(Ort::MemoryInfo& memoryInfo,
                         const std::string& text,
                         const std::string& lang,
                         const Style& style,
                         int totalStep,
                         float speed = 1.05f,
                         float silenceDuration = 0.3f);

    int getSampleRate() const { return sampleRate_; }

private:
    // Runs all four ONNX models for one batch of text.
    SynthesisResult infer(Ort::MemoryInfo& memoryInfo,
                          const std::vector<std::string>& textList,
                          const std::vector<std::string>& langList,
                          const Style& style,
                          int totalStep,
                          float speed);

    void sampleNoisyLatent(const std::vector<float>& duration,
                           std::vector<std::vector<std::vector<float>>>& noisyLatent,
                           std::vector<std::vector<std::vector<float>>>& latentMask);

    Config cfgs_;
    UnicodeProcessor* textProcessor_ = nullptr;
    Ort::Session* dpOrt_ = nullptr;
    Ort::Session* textEncOrt_ = nullptr;
    Ort::Session* vectorEstOrt_ = nullptr;
    Ort::Session* vocoderOrt_ = nullptr;
    int sampleRate_ = 24000;
    int baseChunkSize_ = 0;
    int chunkCompressFactor_ = 0;
    int latentDim_ = 0;
};

// Resource loading and output helpers used by the public add-on wrapper.
Config loadCfgs(const std::string& onnxDir);
std::unique_ptr<UnicodeProcessor> loadTextProcessor(const std::string& onnxDir);
OnnxModels loadOnnxAll(Ort::Env& env, const std::string& onnxDir, const Ort::SessionOptions& opts);
Style loadVoiceStyle(const std::string& voiceStylePath);
void writeWavFile(const std::string& filename, const std::vector<float>& audioData, int sampleRate);
// Clears temporary storage that keeps ONNX tensor data alive during inference.
void clearTensorBuffers();

} // namespace ofxSupertonicCore
