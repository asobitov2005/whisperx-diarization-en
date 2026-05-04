import os
import gc
import json
import torch
import whisperx
from whisperx.diarize import DiarizationPipeline
import time

def process_audio(audio_path, output_dir, hf_token):
    # Fayl nomidan faqat nomini olish (extension'siz)
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    json_path = os.path.join(output_dir, f"{base_name}.json")
    
    # Agar oldin qilingan bo'lsa o'tkazib yuborish
    if os.path.exists(json_path):
        print(f"[O'TKAZIB YUBORILDI] {base_name} allaqachon tayyor.")
        return

    print(f"\n[{base_name}] Transkripsiya jarayoni boshlandi...")
    start_time = time.time()
    
    # Umumiy sozlamalar (GTX 1650 4GB uchun eng optimal sozlamalar)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "int8" # 8-bit quantization - 4GB VRAM uchun juda muhim!
    batch_size = 4        # VRAM ga qarab buni 2 ga tushirish mumkin
    
    # -------------------------------------------------------------
    # 1-QADAM: TRANSCRIBE (Ovozni matnga aylantirish)
    # -------------------------------------------------------------
    print("  -> 1/3: Whisper modeli yuklanmoqda (medium.en, int8)...")
    # 'medium.en' ishlatamiz chunki medium ingliz tili uchun optimal va 4GB ga sig'adi
    model = whisperx.load_model("medium.en", device, compute_type=compute_type)
    
    audio = whisperx.load_audio(audio_path)
    print("  -> Transkripsiya qilinmoqda...")
    result = model.transcribe(audio, batch_size=batch_size)
    
    # Xotirani tozalash (VRAM ni bo'shatish uchun)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------
    # 2-QADAM: ALIGNMENT (So'zlarni aniq vaqtga to'g'rilash)
    # -------------------------------------------------------------
    print("  -> 2/3: Alignment modeli yuklanmoqda...")
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    
    print("  -> Vaqtlar tekislanmoqda...")
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
    
    # Xotirani yana tozalash
    del model_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------
    # 3-QADAM: DIARIZATION (Gapiruvchilarni ajratish)
    # -------------------------------------------------------------
    print("  -> 3/3: Diarization modeli yuklanmoqda (Bu biroz vaqt olishi mumkin)...")
    diarize_model = DiarizationPipeline(use_auth_token=hf_token, device=device)
    
    print("  -> Ovozlar ajratilmoqda...")
    diarize_segments = diarize_model(audio)
    
    # Gapiruvchilarni so'zlarga biriktirish
    result = whisperx.assign_word_speakers(diarize_segments, result)
    
    # Xotirani oxirgi marta tozalash
    del diarize_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------
    # 4-QADAM: Natijani JSON formatda chiroyli qilib saqlash
    # -------------------------------------------------------------
    output_data = {
        "file_name": os.path.basename(audio_path),
        "language": result.get("language", "en"),
        "total_speakers": len(diarize_segments["speaker"].unique()) if not diarize_segments.empty else 0,
        "segments": []
    }

    # JSON tuzilishini sodda va o'qilishi oson holatga keltirish
    for segment in result["segments"]:
        seg_data = {
            "speaker": segment.get("speaker", "UNKNOWN"),
            "start": round(segment.get("start", 0), 2),
            "end": round(segment.get("end", 0), 2),
            "text": segment.get("text", "").strip(),
            "words": [] # agar har bir so'zning vaqti kerak bo'lsa buni ham to'ldirish mumkin
        }
        
        if "words" in segment:
             for word in segment["words"]:
                 word_data = {
                     "word": word.get("word", ""),
                     "start": round(word.get("start", 0), 2) if "start" in word else None,
                     "end": round(word.get("end", 0), 2) if "end" in word else None,
                 }
                 seg_data["words"].append(word_data)
                 
        output_data["segments"].append(seg_data)

    # JSON faylni saqlash
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)
        
    end_time = time.time()
    print(f"[TUGADI] {base_name} muvaffaqiyatli saqlandi -> {json_path}")
    print(f"Bajarilgan vaqt: {round(end_time - start_time, 2)} soniya.")

def main():
    print("=== WhisperX Medium.EN (INT8) Diarization ===")
    
    # Papka yo'llarini so'rash
    input_dir = input("Audio fayllar joylashgan papka yo'lini kiriting (masalan, C:/audios yoki ./audios): ").strip()
    output_dir = input("Natijalar qayerga saqlansin (masalan, C:/outputs yoki ./outputs): ").strip()
    
    # HuggingFace tokenini so'rash (Diarization uchun juda muhim)
    print("\nDiarization ishlashi uchun Hugging Face (HF) tokeni kerak.")
    print("Agar yo'q bo'lsa, huggingface.co saytidan oling va pyannote/speaker-diarization-3.1 ga ruxsat bering.")
    hf_token = input("Hugging Face Tokeningizni kiriting: ").strip()

    if not os.path.isdir(input_dir):
        print("XATO: Kiritilgan audio papkasi topilmadi!")
        return
    
    # Natija papkasi yo'q bo'lsa yaratish
    os.makedirs(output_dir, exist_ok=True)

    # Papkadagi barcha audio fayllarni ro'yxatga olish
    valid_extensions = ('.mp3', '.wav', '.m4a', '.flac', '.ogg')
    audio_files = [
        os.path.join(input_dir, f) 
        for f in os.listdir(input_dir) 
        if f.lower().endswith(valid_extensions)
    ]

    if not audio_files:
        print(f"[{input_dir}] ichida hech qanday audio fayl topilmadi.")
        return

    print(f"\nJami {len(audio_files)} ta fayl topildi. Jarayon boshlanmoqda...\n")

    for audio_path in audio_files:
        try:
            process_audio(audio_path, output_dir, hf_token)
        except Exception as e:
            print(f"\n[XATOLIK YUZ BERDI] {audio_path} faylini ishlashda xatolik: {e}")
            # Xatolikdan keyin ham VRAM bo'shab qolishi uchun kafolat:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
