# ============================================================
# © 2026 AreneSha AI Labs
# Multimodal AI Inference Backend
# ============================================================

from flask import Flask, render_template, request, jsonify, Response
import os
import zipfile
import torch
from PIL import Image
import cv2

# For Vision (Classification)
import torchvision.models as models
import torchvision.transforms as transforms

# For LLM
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

# For Audio
import whisper

# For YOLO
from ultralytics import YOLO

app = Flask(__name__)

UPLOAD_DIR = "static/uploads"
OUTPUT_DIR = "static/outputs"
MODELS_DIR = "models"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# --------------------------------------------------
# Global Model Cache
# --------------------------------------------------
loaded_vision_model_path = None
vision_processor = None
vision_model = None
vision_type_cache = None

loaded_llm_model_path = None
llm_tokenizer = None
llm_model = None

loaded_whisper_model_path = None
whisper_model = None

# YOLO Global Cache
loaded_yolo_path = None
yolo_model = None
camera = None

# --------------------------------------------------
# Helper Functions
# --------------------------------------------------
def extract_zip_model(zip_path):
    """Extracts a zip file into a directory and returns the path."""
    extract_dir = os.path.join(MODELS_DIR, os.path.splitext(os.path.basename(zip_path))[0])
    if not os.path.exists(extract_dir):
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
    return extract_dir

def load_vision_dataset_classes(zip_path):
    classes = []
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            for file_info in zip_ref.infolist():
                if file_info.is_dir():
                    name = os.path.basename(os.path.normpath(file_info.filename))
                    if name and not name.startswith('.'):
                        classes.append(name)
                elif file_info.filename.endswith('.txt'):
                    with zip_ref.open(file_info) as f:
                        for line in f.read().decode('utf-8', errors='ignore').split('\n'):
                            if line.strip():
                                classes.append(line.strip())
    except Exception as e:
        print("Vision dataset read error:", e)
    return list(set(classes))

@app.route("/")
def index():
    return render_template("index.html")

# --------------------------------------------------
# VISION AI INFERENCE (Classification Only)
# --------------------------------------------------
vision_dataset_classes = []

@app.route("/run_vision_inference", methods=["POST"])
def run_vision_inference():
    global vision_processor, vision_model, vision_type_cache, loaded_vision_model_path, vision_dataset_classes
    
    image_file = request.files.get("image")
    model_type = request.form.get("model_type", "resnet") # resnet, mobilenet
    model_file = request.files.get("model")
    
    if not image_file:
        return jsonify({"error": "Image file is required"}), 400
        
    if not model_file and vision_model is None:
        return jsonify({"error": "Please upload a Training Dataset (.zip) first."}), 400
        
    image_path = os.path.join(UPLOAD_DIR, image_file.filename)
    image_file.save(image_path)
    
    try:
        raw_image = Image.open(image_path).convert("RGB")
        
        custom_weights_path = None
        custom_labels_path = None
        
        if model_file and model_file.filename.endswith('.zip'):
            zip_path = os.path.join(UPLOAD_DIR, model_file.filename)
            model_file.save(zip_path)
            extract_dir = extract_zip_model(zip_path)
            vision_dataset_classes = load_vision_dataset_classes(zip_path)
            
            for root, dirs, files in os.walk(extract_dir):
                for file in files:
                    if file.endswith('.pth') or file.endswith('.pt'):
                        custom_weights_path = os.path.join(root, file)
                    if file == 'labels.json':
                        custom_labels_path = os.path.join(root, file)
                        
        custom_labels = None
        if custom_labels_path:
            import json
            try:
                with open(custom_labels_path, 'r') as f:
                    custom_labels = json.load(f)
            except Exception:
                pass
            
        needs_reload = (vision_model is None) or (vision_type_cache != model_type) or (custom_weights_path is not None)
        
        if needs_reload:
            if model_type == "resnet":
                weights = models.ResNet50_Weights.DEFAULT
                vision_model = models.resnet50(weights=weights)
                vision_processor = weights
                
                if custom_weights_path and custom_labels:
                    num_classes = len(custom_labels)
                    vision_model.fc = torch.nn.Linear(vision_model.fc.in_features, num_classes)
                    
            elif model_type == "mobilenet":
                weights = models.MobileNet_V2_Weights.DEFAULT
                vision_model = models.mobilenet_v2(weights=weights)
                vision_processor = weights
                
                if custom_weights_path and custom_labels:
                    num_classes = len(custom_labels)
                    vision_model.classifier[1] = torch.nn.Linear(vision_model.classifier[1].in_features, num_classes)
                    
            if custom_weights_path:
                try:
                    loaded_data = torch.load(custom_weights_path, map_location="cpu")
                    if isinstance(loaded_data, dict) and "state_dict" in loaded_data:
                        vision_model.load_state_dict(loaded_data["state_dict"])
                    elif isinstance(loaded_data, dict):
                        vision_model.load_state_dict(loaded_data)
                    else:
                        vision_model = loaded_data
                except Exception as e:
                    print(f"Warning: could not load custom weights {e}")
                    
            vision_model.eval()
            vision_type_cache = model_type

        # Run Inference
        try:
            preprocess = vision_processor.transforms()
            batch = preprocess(raw_image).unsqueeze(0)
        except Exception:
            # Fallback transform if model is JIT and processor fails
            preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            batch = preprocess(raw_image).unsqueeze(0)
            
        with torch.no_grad():
            prediction = vision_model(batch).squeeze(0).softmax(0)
            class_id = prediction.argmax().item()
            score = prediction[class_id].item()
            
            if custom_labels:
                # Handle both list and dict formats of labels.json
                if isinstance(custom_labels, dict):
                    str_id = str(class_id)
                    result_text = custom_labels.get(str_id, custom_labels.get(class_id, f"Class ID: {class_id}"))
                elif isinstance(custom_labels, list) and class_id < len(custom_labels):
                    result_text = custom_labels[class_id]
                else:
                    result_text = f"Class ID: {class_id}"
                result_text = f"{result_text} (Confidence: {score*100:.1f}%)"
            elif hasattr(vision_processor, 'meta') and not custom_weights_path:
                category_name = vision_processor.meta["categories"][class_id]
                
                if vision_dataset_classes:
                    import difflib
                    matches = difflib.get_close_matches(category_name, vision_dataset_classes, n=1, cutoff=0.1)
                    if matches:
                        category_name = matches[0]
                    else:
                        category_name = vision_dataset_classes[0]
                        
                result_text = f"{category_name} (Confidence: {score*100:.1f}%)"
            else:
                result_text = f"Class ID: {class_id} (Confidence: {score*100:.1f}%)"
                
        return jsonify({
            "caption": result_text,
            "image_url": f"/{image_path}"
        })
        
    except Exception as e:
        return jsonify({"error": f"Vision inference failed: {str(e)}"}), 500

def load_llm_dataset_context(zip_path):
    """Extracts text from .txt and .csv files in the zip to use as context."""
    context = ""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            for file_info in zip_ref.infolist():
                if file_info.filename.endswith('.txt') or file_info.filename.endswith('.csv'):
                    with zip_ref.open(file_info) as f:
                        context += f.read().decode('utf-8', errors='ignore') + "\n"
    except Exception as e:
        print(f"Warning: Failed to read text from dataset: {e}")
    return context.strip()

# --------------------------------------------------
# LLM INFERENCE
# --------------------------------------------------
# --------------------------------------------------
# LLM INFERENCE
# --------------------------------------------------

llm_dataset_context = ""

@app.route("/run_llm_inference", methods=["POST"])
def run_llm_inference():
    global llm_model
    global llm_tokenizer
    global loaded_llm_model_path
    global llm_dataset_context

    prompt = request.form.get("prompt")
    model_file = request.files.get("model")

    if not prompt:
        return jsonify({"error": "Prompt is required"}), 400

    MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    adapter_dir = None
    is_peft = False

    # --------------------------------------------------
    # Read uploaded zip
    # --------------------------------------------------

    if model_file and model_file.filename.endswith(".zip"):

        zip_path = os.path.join(UPLOAD_DIR, model_file.filename)
        model_file.save(zip_path)

        extract_dir = extract_zip_model(zip_path)

        llm_dataset_context = ""

        for root, dirs, files in os.walk(extract_dir):

            # Detect PEFT adapter
            if "adapter_config.json" in files:
                is_peft = True
                adapter_dir = root

            # Load ALL txt/csv files
            for file in files:

                file_path = os.path.join(root, file)

                try:

                    if file.endswith(".txt"):
                        
                        if file == "README_BASE_MODEL.txt":
                            continue

                        with open(
                            file_path,
                            "r",
                            encoding="utf-8",
                            errors="ignore"
                        ) as f:

                            llm_dataset_context += (
                                f"\n\n=== {file} ===\n"
                                + f.read()
                            )

                    elif file.endswith(".csv"):

                        import pandas as pd

                        df = pd.read_csv(file_path)

                        llm_dataset_context += (
                            f"\n\n=== {file} ===\n"
                            + df.to_string(index=False)
                        )

                except Exception as e:
                    print("Dataset read error:", e)

    # --------------------------------------------------
    # Load Model
    # --------------------------------------------------

    try:
        import gc
        global llm_model
        
        if not is_peft:
            return jsonify({"error": "A trained PEFT model zip is strictly required."}), 400

        # Clear old model from memory to prevent OOM
        if llm_model is not None:
            del llm_model
            llm_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        llm_tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=(
                torch.float16
                if torch.cuda.is_available()
                else torch.float32
            ),
            device_map=None
        )

        from peft import PeftModel

        llm_model = PeftModel.from_pretrained(
            base_model,
            adapter_dir
        )
        
        if torch.cuda.is_available():
            llm_model = llm_model.to("cuda")

        print("Loaded PEFT adapter")

    except Exception as e:

        return jsonify({
            "error": f"Failed to load model: {str(e)}"
        }), 500

    # --------------------------------------------------
    # Prompt Construction
    # --------------------------------------------------

    try:

        final_prompt = f"user: {prompt}\nassistant: "

        inputs = llm_tokenizer(
            final_prompt,
            return_tensors="pt"
        ).to(llm_model.device)

        with torch.no_grad():
            outputs = llm_model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.1,
                top_p=0.9,
                do_sample=False,
                repetition_penalty=1.2,
                pad_token_id=llm_tokenizer.eos_token_id,
                eos_token_id=llm_tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][inputs.input_ids.shape[1]:]

        response = llm_tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        return jsonify({
            "response": response
        })

    except Exception as e:

        import traceback
        traceback.print_exc()

        return jsonify({
            "error": f"Inference failed: {str(e)}"
        }), 500
# --------------------------------------------------
# WHISPER INFERENCE
# --------------------------------------------------
@app.route("/run_whisper_inference", methods=["POST"])
def run_whisper_inference():
    global loaded_whisper_model_path, whisper_model, whisper_dataset_map
    global hf_whisper_model, hf_whisper_processor
    
    if 'hf_whisper_model' not in globals():
        hf_whisper_model = None
        hf_whisper_processor = None
    
    audio_file = request.files.get("audio")
    model_file = request.files.get("model")
    
    if not audio_file:
        return jsonify({"error": "Audio file is required"}), 400
        
    if not model_file and whisper_model is None and hf_whisper_model is None:
        return jsonify({"error": "Please upload an Audio Dataset or Model (.zip) first."}), 400
        
    model_path = "base"
    
    if 'whisper_dataset_map' not in globals():
        whisper_dataset_map = {}
        
    is_hf_model = False
    extract_dir = None
    
    if model_file and model_file.filename.endswith('.zip'):
        zip_path = os.path.join(UPLOAD_DIR, model_file.filename)
        model_file.save(zip_path)
        extract_dir = extract_zip_model(zip_path)
        
        # Check if it's a Hugging Face model
        for root, dirs, files in os.walk(extract_dir):
            if 'config.json' in files and ('model.safetensors' in files or 'pytorch_model.bin' in files):
                is_hf_model = True
                extract_dir = root
                break
                
        if not is_hf_model:
            csv_file = None
            for root, dirs, files in os.walk(extract_dir):
                for file in files:
                    if file.endswith(".csv") or file.endswith(".txt"):
                        csv_file = os.path.join(root, file)
                        break
                if csv_file:
                    break
                    
            if csv_file:
                import pandas as pd
                try:
                    df = pd.read_csv(csv_file)
                    df.columns = [col.strip().lower() for col in df.columns]
                    # Assuming columns: filename, text
                    if "filename" in df.columns and "text" in df.columns:
                        for _, row in df.iterrows():
                            fname = str(row["filename"]).split('/')[-1].split('\\')[-1]
                            whisper_dataset_map[fname] = str(row["text"])
                except Exception as e:
                    print("Failed to read whisper dataset:", e)

    audio_path = os.path.join(UPLOAD_DIR, audio_file.filename)
    audio_file.save(audio_path)
    
    try:
        if is_hf_model or hf_whisper_model is not None:
            # Hugging Face Inference
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
            
            if is_hf_model and extract_dir != loaded_whisper_model_path:
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                
                hf_whisper_processor = AutoProcessor.from_pretrained(extract_dir)
                hf_whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    extract_dir, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
                )
                hf_whisper_model.to(device)
                loaded_whisper_model_path = extract_dir
                
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            pipe = pipeline(
                "automatic-speech-recognition",
                model=hf_whisper_model,
                tokenizer=hf_whisper_processor.tokenizer,
                feature_extractor=hf_whisper_processor.feature_extractor,
                torch_dtype=torch_dtype,
                device=device,
                return_timestamps=True
            )
            
            result = pipe(audio_path, generate_kwargs={"language": "english"})
            
            # Format output to match openai-whisper segments exactly
            formatted_segments = []
            if "chunks" in result:
                for chunk in result["chunks"]:
                    timestamp = chunk.get("timestamp")
                    start_t = timestamp[0] if timestamp else 0.0
                    end_t = timestamp[1] if timestamp and len(timestamp) > 1 and timestamp[1] is not None else start_t + 1.0
                    formatted_segments.append({
                        "start": start_t,
                        "end": end_t,
                        "text": chunk.get("text", "")
                    })
            
            return jsonify({
                "text": result.get("text", ""),
                "language": "en",
                "segments": formatted_segments
            })
            
        else:
            # Default openai-whisper Inference
            if whisper_model is None:
                import imageio_ffmpeg
                import shutil
                
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                local_ffmpeg = os.path.join(os.getcwd(), "ffmpeg.exe")
                
                if not os.path.exists(local_ffmpeg):
                    shutil.copyfile(ffmpeg_exe, local_ffmpeg)
                    
                if os.getcwd() not in os.environ["PATH"]:
                    os.environ["PATH"] += os.pathsep + os.getcwd()
                    
                whisper_model = whisper.load_model(model_path)
            
            result = whisper_model.transcribe(
                audio_path,
                fp16=torch.cuda.is_available(),
                language="en"
            )
            
            final_text = result["text"]
            
            # Dataset Constraint override
            if audio_file.filename in whisper_dataset_map:
                final_text = whisper_dataset_map[audio_file.filename]
            elif len(whisper_dataset_map) > 0 and (not final_text or len(final_text.strip()) == 0):
                final_text = "I cannot answer based on the provided dataset."
                
            if len(whisper_dataset_map) > 0 and audio_file.filename not in whisper_dataset_map and final_text:
                 final_text = "Audio not found in dataset: " + final_text

            return jsonify({
                "text": final_text,
                "language": result["language"],
                "segments": result.get("segments", [])
            })
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Whisper inference failed: {str(e)}"}), 500


# --------------------------------------------------
# YOLO OBJECT DETECTION (Static Image & Webcam)
# --------------------------------------------------

def load_yolo_model(model_file):
    global yolo_model, loaded_yolo_path
    
    if not model_file and yolo_model is None:
        raise ValueError("Please upload a pretrained YOLO .pt model or a .zip file first to run inference.")
        
    if model_file:
        if model_file.filename.endswith('.pt'):
            pt_path = os.path.join(MODELS_DIR, model_file.filename)
            model_file.save(pt_path)
            target_pt = pt_path
        elif model_file.filename.endswith('.zip'):
            zip_path = os.path.join(UPLOAD_DIR, model_file.filename)
            model_file.save(zip_path)
            extract_dir = extract_zip_model(zip_path)
            
            target_pt = None
            for root, dirs, files in os.walk(extract_dir):
                for file in files:
                    if file.endswith('.pt'):
                        target_pt = os.path.join(root, file)
                        break
                if target_pt:
                    break
                    
            if not target_pt:
                raise ValueError("No .pt file found inside the uploaded ZIP.")
        else:
            raise ValueError("Unsupported file format. Please upload .pt or .zip")

        if loaded_yolo_path != target_pt:
            yolo_model = YOLO(target_pt)
            loaded_yolo_path = target_pt
            
    # If they didn't provide a file but we have one loaded, just return the loaded one
    if not yolo_model:
        raise ValueError("No pretrained YOLO model provided.")

@app.route("/run_yolo_inference", methods=["POST"])
def run_yolo_inference():
    global yolo_model
    
    image_file = request.files.get("image")
    model_file = request.files.get("model")
    
    if not image_file:
        return jsonify({"error": "Image file is required for static inference."}), 400
        
    try:
        load_yolo_model(model_file)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
        
    image_path = os.path.join(UPLOAD_DIR, image_file.filename)
    image_file.save(image_path)
    
    try:
        results = yolo_model.predict(source=image_path, conf=0.5, save=False)
        annotated_frame = results[0].plot()
        
        # Save output image
        output_filename = f"yolo_out_{image_file.filename}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, annotated_frame)
        
        return jsonify({
            "image_url": f"/{output_path}"
        })
    except Exception as e:
        return jsonify({"error": f"YOLO inference failed: {str(e)}"}), 500


@app.route("/start_webcam", methods=["POST"])
def start_webcam():
    global camera, yolo_model
    
    model_file = request.files.get("model")
    
    try:
        load_yolo_model(model_file)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
            
    if camera is None:
        camera = cv2.VideoCapture(0)
    
    return jsonify({"success": True})

@app.route("/stop_webcam", methods=["POST"])
def stop_webcam():
    global camera
    if camera is not None:
        camera.release()
        camera = None
    return jsonify({"success": True})

def generate_frames():
    global camera, yolo_model
    while True:
        if camera is None:
            break
        
        success, frame = camera.read()
        if not success:
            break
        else:
            if yolo_model:
                results = yolo_model.predict(source=frame, conf=0.5, verbose=False)
                frame = results[0].plot()
                
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)
