import os
import numpy as np
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from .apps import PredictorConfig
from .model_pipeline import get_rainfall_advisory, predict_image

CLASS_NAMES = ['No Rain', 'Light Rain', 'Heavy Rain']
RAINFALL_LABELS = {
    'No to Low Rain': 'No to Low Rain',
    'Low to Medium Rain': 'Low to Medium Rain',
    'Medium to Heavy Rain': 'Medium to Heavy Rain',
}

def index(request):
    context = {
        'model_error': getattr(PredictorConfig, 'model_error', None)
    }
    
    if request.method == 'POST' and request.FILES.get('cloud_image'):
        # 1. Save uploaded image temporarily
        uploaded_file = request.FILES['cloud_image']
        fs = FileSystemStorage()
        filename = fs.save(uploaded_file.name, uploaded_file)
        file_url = fs.url(filename)
        img_path = fs.path(filename)
        
        context['image_url'] = file_url
        
        # 2. Check if TensorFlow is available and model is loaded
        if PredictorConfig.model is not None:
            try:
                predicted_class, confidence = predict_image(img_path, model_path='xception_rainfall_model.keras')
                context['prediction'] = predicted_class
                context['confidence'] = f"{confidence:.2f}%"
                context['confidence_value'] = confidence
                context['advisory'] = get_rainfall_advisory(predicted_class)
                context['is_fallback'] = False
            except Exception as e:
                context['error'] = f"Inference execution failed: {e}"
        else:
            # 3. Fallback Heuristic Engine using PIL (Pillow)
            # Analyze image average brightness/grayscale to simulate cloud darkness:
            # - Dark grey/black clouds usually indicate impending heavy rainfall.
            # - White fluffy clouds indicate light or no rain.
            try:
                from PIL import Image
                with Image.open(img_path) as img:
                    img_resized = img.resize((299, 299))
                    img_gray = img_resized.convert('L')
                    arr = np.array(img_gray)
                    mean_brightness = float(np.mean(arr))
                    
                    # Brightness heuristics:
                    # - Very dark (mean_brightness < 90) -> Heavy Rain
                    # - Mid grey (90 <= mean_brightness < 165) -> Light Rain
                    # - Bright/White (mean_brightness >= 165) -> No Rain
                    if mean_brightness < 90:
                        predicted_class = 'Medium to Heavy Rain'
                        # Scale confidence based on darkness (darker = higher confidence)
                        confidence = 70.0 + (90.0 - mean_brightness) / 90.0 * 28.0
                    elif mean_brightness < 165:
                        predicted_class = 'Low to Medium Rain'
                        # Higher confidence closer to middle of spectrum
                        confidence = 65.0 + (35.0 - abs(mean_brightness - 127.5) / 37.5 * 10.0)
                    else:
                        predicted_class = 'No to Low Rain'
                        # Scale confidence based on brightness (brighter = higher confidence)
                        confidence = 75.0 + (mean_brightness - 165.0) / 90.0 * 23.0
                    
                    # Cap confidence bounds
                    confidence = min(max(confidence, 55.0), 99.8)
                    
                    context['prediction'] = predicted_class
                    context['confidence'] = f"{confidence:.2f}%"
                    context['confidence_value'] = confidence
                    context['advisory'] = get_rainfall_advisory(predicted_class)
                    context['is_fallback'] = True
                    
                    if not context.get('model_error'):
                        context['model_error'] = "TensorFlow is offline. Classification running on Fallback Heuristics."
            except Exception as e:
                context['error'] = f"Fallback classification failed: {e}"

    return render(request, 'predictor/index.html', context)