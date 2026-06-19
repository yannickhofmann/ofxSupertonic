meta:
	ADDON_NAME = ofxSupertonic
	ADDON_DESCRIPTION = openFrameworks wrapper for Supertonic lightning-fast ONNX text-to-speech
	ADDON_AUTHOR = Yannick Hofmann
	ADDON_TAGS = "tts" "speech" "onnx" "supertone" "supertonic" "audio" "ai"
	ADDON_URL = https://github.com/yannickhofmann/ofxSupertonic

common:
	ADDON_SOURCES = src/ofxSupertonic.cpp src/ofxSupertonicCore.cpp
	ADDON_INCLUDES = src
	ADDON_INCLUDES += libs/onnxruntime/include

linux64:
	ADDON_LIBS = libs/onnxruntime/lib/linux64/libonnxruntime.so.1.23.2
	ADDON_LDFLAGS = -Wl,-rpath,'$$$$ORIGIN/../../../ofxSupertonic/libs/onnxruntime/lib/linux64'

linuxaarch64:
	ADDON_LIBS = libs/onnxruntime/lib/linuxaarch64/libonnxruntime.so.1.23.2
	ADDON_LDFLAGS = -Wl,-rpath,'$$$$ORIGIN/../../../ofxSupertonic/libs/onnxruntime/lib/linuxaarch64'

linuxarm64:
	ADDON_LIBS = libs/onnxruntime/lib/linuxarm64/libonnxruntime.so.1.23.2
	ADDON_LDFLAGS = -Wl,-rpath,'$$$$ORIGIN/../../../ofxSupertonic/libs/onnxruntime/lib/linuxarm64'

osx:
	# The official 1.23.2 macOS binary requires macOS 13.4's libc++ and cannot
	# run on older supported systems. Keep a macOS-compatible runtime and its
	# matching headers separate from the other platform packages.
	ADDON_INCLUDES = src
	ADDON_INCLUDES += libs/onnxruntime/include-macos
	ADDON_LIBS = libs/onnxruntime/lib/macos/libonnxruntime.1.17.1.dylib
	# OF copies addon dylibs next to the .app in bin/. The executable lives in
	# bin/example_tts.app/Contents/MacOS, so make that copy visible to dyld.
	ADDON_LDFLAGS = -Wl,-rpath,@loader_path/../../..

vs:
	ADDON_LIBS = libs/onnxruntime/lib/win64/onnxruntime.lib
	ADDON_DLLS_TO_COPY = libs/onnxruntime/lib/win64/onnxruntime.dll
