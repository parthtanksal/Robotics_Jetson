
KYRO WAKE WORD MODEL
Version: 1.0
Wake phrase: Hey Kyro

This is the original trained baseline model.

Files:
- kyro_wakeword.onnx
- kyro_wakeword.pt
- training_metadata.json
- evaluation_report.json

Input:
- 28 x 96 audio embeddings

Output:
- Wake-word probability

Framework:
- OpenWakeWord 0.5.1
- ONNX Runtime

IMPORTANT:
Preserve this version. Do not overwrite it during future training.
The ONNX file is the classifier model, not a standalone
OpenWakeWord package. OpenWakeWord's audio preprocessing
models are also required for deployment.
