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

 #include "ofApp.h"

//--------------------------------------------------------------
void ofApp::setup() {
    ofSetWindowTitle("ofxSupertonic Example");
    ofSetFrameRate(60);
    ofBackground(24);

    // ofToDataPath() creates absolute paths relative to the bin/data folder.
    modelDir = ofToDataPath("models/onnx", true);
    voiceStylePath = ofToDataPath("models/voice_styles/M1.json", true);
    outputWavPath = ofToDataPath("temp_supertonic.wav", true);

    // Configure and load the speech model.
    ofxSupertonic::Settings settings;
    settings.onnxDir = modelDir;
    settings.voiceStylePath = voiceStylePath;
    settings.totalStep = 6;
    settings.speed = 1.2f;
    settings.defaultLang = "de";

    if (soundtonic.setup(settings)) {
        status = "Ready. Click Speak for low-latency TTS.";
    } else {
        status = "Setup failed: " + soundtonic.getLastError();
    }

    // Create the controls and add them to the GUI panel.
    gui.setup("Supertonic");
    gui.setPosition(20, 50);
    textInput.setup("Text", "Wer will mit zum See kommen und ins kalte Wasser springen? Ich freue mich schon den ganzen Winter auf die ersten warmen Sonnenstrahlen. Jetzt ist es endlich soweit. Super!");
    langInput.setup("Lang", "de");
    gui.add(&textInput);
    gui.add(&langInput);
    gui.add(totalStep.set("Steps", 6, 1, 10));
    gui.add(speed.set("Speed", 1.20f, 0.8f, 1.5f));
    speakButton.setup("Speak");
    gui.add(&speakButton);
    // When the button is clicked, openFrameworks calls onSpeakPressed().
    speakButton.addListener(this, &ofApp::onSpeakPressed);
}

//--------------------------------------------------------------
void ofApp::update() {
    // Update the status when the audio player has finished.
    if (speaking && !soundPlayer.isPlaying()) {
        speaking = false;
        status = "Playback finished.";
    }
}

//--------------------------------------------------------------
void ofApp::draw() {
    ofSetColor(255);
    ofDrawBitmapString("ofxSupertonic lightning-fast text-to-speech", 20, 28);
    gui.draw();
    ofDrawBitmapString("Status: " + status, 20, gui.getPosition().y + gui.getHeight() + 24);
    ofDrawBitmapString("Model dir: " + modelDir, 20, gui.getPosition().y + gui.getHeight() + 48);
    ofDrawBitmapString("Voice style: " + voiceStylePath, 20, gui.getPosition().y + gui.getHeight() + 72);
}

//--------------------------------------------------------------
void ofApp::onSpeakPressed() {
    // Audio can only be generated after the model has loaded successfully.
    if (!soundtonic.isReady()) {
        status = "Not ready: " + soundtonic.getLastError();
        return;
    }

    // Apply the current GUI values to this synthesis.
    auto settings = soundtonic.getSettings();
    soundtonic.updateRuntimeSettings(totalStep, speed, settings.silenceDuration, langInput);

    // Convert the entered text into a temporary WAV file.
    if (!soundtonic.synthesizeToFile(textInput, outputWavPath, langInput)) {
        status = "Synthesis failed: " + soundtonic.getLastError();
        return;
    }

    // Load the generated file and play it immediately.
    soundPlayer.stop();
    if (!soundPlayer.load(outputWavPath)) {
        status = "Generated WAV but failed to load it for playback.";
        return;
    }

    soundPlayer.play();
    speaking = true;
    status = "Speaking...";
}

//--------------------------------------------------------------
void ofApp::exit() {
    // Remove the listener before the app and its GUI are destroyed.
    speakButton.removeListener(this, &ofApp::onSpeakPressed);
    soundPlayer.stop();
}
