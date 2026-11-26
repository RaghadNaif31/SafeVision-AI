# SafeVision AI
Workplace PPE image detection prototype. Python / Flask / YOLOv8.

## Windows setup (VS Code terminal)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```
Open http://127.0.0.1:5000. First analysis downloads pretrained weights from Hugging Face. Internet access and sufficient RAM are required. You may alternatively set PPE_WEIGHTS to a trusted local checkpoint.

Image inference uses a fixed 0.30 confidence threshold to favor recall; this is not calibrated or validated. Image upload, inference, detection counts, annotated JPEG and CSV export are implemented. Live camera, recorded video, CCTV and automated alerts are roadmap only. Counts are object detections, not worker-level compliance. No accuracy claim or operational safety certification is made. Only use authorized images. No login or persistent database.

Model credit: https://huggingface.co/Hexmon/vyra-yolo-ppe-detection (model card lists CC BY 4.0). Ultralytics has separate licensing terms: https://www.ultralytics.com/license ; review all applicable model, dataset and software terms before redistribution or public deployment. Model weights are not included. The checkpoint is pinned to a known revision; load only trusted weights.

For Linux hosting use `gunicorn --workers 1 --threads 2 --timeout 300 --bind 0.0.0.0:$PORT app:app`. A CPU host with sufficient RAM is necessary; free tiers may not fit the model. GitHub Pages cannot execute Flask. Add authentication/rate limiting and review privacy before public deployment.
