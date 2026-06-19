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

#include "ofxSupertonic.h"

//--------------------------------------------------------------
bool ofxSupertonic::setup(const Settings& settings) {
    settings_ = settings;
    lastError_.clear();
    ready_ = false;

    try {
        if (settings_.onnxDir.empty()) {
            return fail("Missing ONNX directory.");
        }

        // Create the shared ONNX Runtime environment and CPU tensor allocator.
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "ofxSupertonic");
        memoryInfo_ = std::make_unique<Ort::MemoryInfo>(
            Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault)
        );

        Ort::SessionOptions opts;
        if (settings_.useGpu) {
            return fail("GPU mode is not implemented in ofxSupertonic yet.");
        }

        // Load text metadata, model configuration, and all ONNX sessions.
        textProcessor_ = ofxSupertonicCore::loadTextProcessor(settings_.onnxDir);
        auto cfgs = ofxSupertonicCore::loadCfgs(settings_.onnxDir);
        models_ = ofxSupertonicCore::loadOnnxAll(*env_, settings_.onnxDir, opts);

        // Connect the loaded sessions into one text-to-speech pipeline.
        tts_ = std::make_unique<ofxSupertonicCore::TextToSpeech>(
            cfgs,
            textProcessor_.get(),
            models_.dp.get(),
            models_.textEnc.get(),
            models_.vectorEst.get(),
            models_.vocoder.get()
        );

        // Load the configured voice style; isReady() also verifies that it is valid.
        if (!settings_.voiceStylePath.empty() && !loadVoiceStyle(settings_.voiceStylePath)) {
            return false;
        }

        ready_ = true;
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

//--------------------------------------------------------------
void ofxSupertonic::updateRuntimeSettings(int totalStep,
                                          float speed,
                                          float silenceDuration,
                                          const std::string& defaultLang) {
    settings_.totalStep = totalStep;
    settings_.speed = speed;
    settings_.silenceDuration = silenceDuration;
    settings_.defaultLang = defaultLang;
}

//--------------------------------------------------------------
bool ofxSupertonic::loadVoiceStyle(const std::string& voiceStylePath) {
    try {
        style_ = std::make_unique<ofxSupertonicCore::Style>(ofxSupertonicCore::loadVoiceStyle(voiceStylePath));
        settings_.voiceStylePath = voiceStylePath;
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

//--------------------------------------------------------------
bool ofxSupertonic::synthesize(const std::string& text,
                               std::vector<float>& audioSamples,
                               int& sampleRate,
                               const std::string& lang) {
    if (!isReady()) {
        return fail("ofxSupertonic is not ready.");
    }
    if (!style_ || !style_->isValid()) {
        return fail("No voice style loaded.");
    }

    try {
        // Release backing buffers left by the previous synthesis call.
        ofxSupertonicCore::clearTensorBuffers();
        // An empty language argument falls back to the configured default.
        const std::string language = lang.empty() ? settings_.defaultLang : lang;
        auto result = tts_->call(*memoryInfo_, text, language, *style_, settings_.totalStep, settings_.speed, settings_.silenceDuration);
        audioSamples = std::move(result.wav);
        sampleRate = tts_->getSampleRate();
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

//--------------------------------------------------------------
bool ofxSupertonic::synthesizeToFile(const std::string& text,
                                     const std::string& wavPath,
                                     const std::string& lang) {
    std::vector<float> audioSamples;
    int sampleRate = 0;
    if (!synthesize(text, audioSamples, sampleRate, lang)) {
        return false;
    }

    try {
        ofxSupertonicCore::writeWavFile(wavPath, audioSamples, sampleRate);
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

//--------------------------------------------------------------
bool ofxSupertonic::isReady() const {
    return ready_ && tts_ && style_ && style_->isValid();
}

//--------------------------------------------------------------
int ofxSupertonic::getSampleRate() const {
    return tts_ ? tts_->getSampleRate() : 0;
}

//--------------------------------------------------------------
bool ofxSupertonic::fail(const std::string& message) {
    lastError_ = message;
    ready_ = false;
    ofLogError("ofxSupertonic") << message;
    return false;
}
