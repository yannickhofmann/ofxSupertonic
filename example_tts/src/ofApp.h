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
#include "ofxGui.h"
#include "ofxSupertonic.h"

class ofApp : public ofBaseApp {
public:
    // Standard lifecycle of an openFrameworks app.
    void setup() override;
    void update() override;
    void draw() override;
    void exit() override;

    // Callback for the Speak button.
    void onSpeakPressed();

private:
    // Speech synthesis and playback of the generated WAV file.
    ofxSupertonic soundtonic;
    ofSoundPlayer soundPlayer;

    // GUI and the input values displayed in it.
    ofxPanel gui;
    ofxTextField textInput;
    ofxTextField langInput;
    ofParameter<int> totalStep;
    ofParameter<float> speed;
    ofxButton speakButton;

    // Text and paths used throughout the app lifetime.
    std::string status;
    std::string modelDir;
    std::string voiceStylePath;
    std::string outputWavPath;
    // Tracks whether update() is waiting for playback to finish.
    bool speaking = false;
};
