# ASL detection

Recognises six American Sign Language signs from a webcam and says them out loud: hello, goodbye, thanks, yes, where and I love you.

MediaPipe finds the hand, a fine-tuned VGG16 classifies the crop, and gTTS speaks the result on a separate thread so the video keeps running.

## Use it

Run the scripts in `src/` in this order:

| Script | What it does |
|---|---|
| `capture_data.py` | record examples of each sign from the webcam |
| `preprocess_data.py` | crop and resize them |
| `train_model.py` | fine-tune VGG16 with an 80/20 split |
| `real_time_detection.py` | run live |

It needs Python with TensorFlow, OpenCV, MediaPipe and gTTS. Speech playback uses `afplay`, so it works on macOS only.

No dataset or trained model is included. You record your own.

MIT licence.
