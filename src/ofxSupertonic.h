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

#include "ofMain.h"
#include "ofxSupertonicCore.h"
#include <memory>

class ofxSupertonic {
public:
    // Settings used when loading the models and creating the TTS pipeline.
    struct Settings {
        std::string onnxDir;
        std::string voiceStylePath;
        bool useGpu = false;
        int totalStep = 2;
        float speed = 1.05f;
        float silenceDuration = 0.3f;
        std::string defaultLang = "en";
    };

    // Loads all model resources. Call this once before synthesizing speech.
    bool setup(const Settings& settings);
    // Updates synthesis values without reloading the models.
    void updateRuntimeSettings(int totalStep, float speed, float silenceDuration, const std::string& defaultLang);

    // Loads the voice characteristics used by subsequent synthesis calls.
    bool loadVoiceStyle(const std::string& voiceStylePath);
    // Generates mono floating-point samples and returns their sample rate.
    bool synthesize(const std::string& text,
                    std::vector<float>& audioSamples,
                    int& sampleRate,
                    const std::string& lang = "");
    // Synthesizes speech and writes it as a 16-bit WAV file.
    bool synthesizeToFile(const std::string& text,
                          const std::string& wavPath,
                          const std::string& lang = "");

    // State and diagnostic information for applications and examples.
    bool isReady() const;
    int getSampleRate() const;
    const std::string& getLastError() const { return lastError_; }
    const Settings& getSettings() const { return settings_; }

private:
    // Stores and logs an error so all public methods report failures consistently.
    bool fail(const std::string& message);

    Settings settings_;
    std::string lastError_;
    bool ready_ = false;

    // ONNX Runtime objects must stay alive for as long as the TTS pipeline uses them.
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::MemoryInfo> memoryInfo_;
    std::unique_ptr<ofxSupertonicCore::UnicodeProcessor> textProcessor_;
    ofxSupertonicCore::OnnxModels models_;
    std::unique_ptr<ofxSupertonicCore::TextToSpeech> tts_;
    std::unique_ptr<ofxSupertonicCore::Style> style_;
};
