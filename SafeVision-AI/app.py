from flask import Flask, render_template, request, jsonify
from PIL import Image, ImageOps, UnidentifiedImageError
from io import BytesIO
from collections import Counter
from threading import Lock
import base64
import os
import logging

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 12 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 25_000_000
model = None
lock = Lock()
LABELS = {'person':'Worker', 'hardhat':'Helmet', 'safety vest':'Safety vest', 'no hardhat':'Missing helmet', 'no safety vest':'Missing vest'}

DETECTION_THRESHOLD = 0.30

def detect(image, confidence=DETECTION_THRESHOLD):
    global model
    with lock:
        if model is None:
            from ultralytics import YOLO
            from huggingface_hub import hf_hub_download
            weights = os.getenv('PPE_WEIGHTS') or hf_hub_download('Hexmon/vyra-yolo-ppe-detection', 'best.pt', revision='0a774c8ddb91b592ea09dcd4bbaa8b3783ad0389')
            model = YOLO(weights)
        result = model.predict(image, conf=confidence, imgsz=640, device='cpu', verbose=False)[0]
        rows = []
        for box in result.boxes:
            raw = str(result.names[int(box.cls.item())]).lower().replace('-', ' ').replace('_', ' ')
            if raw in LABELS:
                rows.append({'label': LABELS[raw], 'confidence': round(float(box.conf.item())*100,1), 'box': [round(float(x)) for x in box.xyxy[0].tolist()]})
    return rows

@app.get('/')
def index():
    return render_template('index.html')

@app.post('/analyze')
def analyze():
    try:
        f = request.files.get('image')
        if not f: return jsonify(error='Select an image first.'), 400
        with Image.open(f.stream) as im:
            if im.format not in ('JPEG','PNG','WEBP'): return jsonify(error='Use JPG, PNG or WebP.'), 400
            image = ImageOps.exif_transpose(im).convert('RGB')
            image.thumbnail((1600,1600))
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
        return jsonify(error='Invalid or oversized image.'), 400
    try:
        rows = detect(image)
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(image)
        try: font = ImageFont.truetype('DejaVuSans.ttf', max(14, image.width//65))
        except OSError: font = ImageFont.load_default()
        for r in rows:
            x,y,x2,y2 = r['box']; label = f"{r['label']} {r['confidence']}%"
            color = '#ef4444' if r['label'].startswith('Missing') else '#22c55e' if r['label'] != 'Worker' else '#60a5fa'
            draw.rectangle((x,y,x2,y2), outline=color, width=max(2,image.width//400))
            b = draw.textbbox((0,0),label,font=font); h=b[3]-b[1]+8; w=b[2]+10; top=max(0,y-h)
            draw.rectangle((x,top,x+w,top+h),fill=color); draw.text((x+5,top+2-b[1]),label,fill='black',font=font)
        buf=BytesIO(); image.save(buf,format='JPEG',quality=90)
        return jsonify(image='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode(), counts=dict(Counter(r['label'] for r in rows)), detections=rows)
    except Exception:
        logging.exception('Analysis failed')
        return jsonify(error='Analysis could not be completed. Please try again or check the server logs.'), 503

@app.errorhandler(413)
def too_large(e): return jsonify(error='Image exceeds the 12 MB limit.'), 413

if __name__ == '__main__': app.run(host='127.0.0.1',port=5000)
