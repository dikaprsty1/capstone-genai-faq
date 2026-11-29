# 🎓 Asisten FAQ Layanan Akademik (GenAI Capstone Project)

Aplikasi asisten tanya-jawab otomatis seputar kebijakan akademik kampus berbasis **Retrieval-Augmented Generation (RAG)**, **Few-Shot Prompting**, **Pydantic Schema Validation**, dan mekanisme **Caching & Fallback**.

## ✨ Fitur Utama
- **RAG (Retrieval-Augmented Generation):** Mengambil konteks kebijakan relevan dari `knowledge_base.json` sebelum menjawab pertanyaan.
- **Structured Output & Validation:** Memvalidasi format keluaran menggunakan skema **Pydantic** (`jawaban`, `kategori`, `butuh_eskalasi_admin`, `sumber_rujukan`) lengkap dengan mekanisme *auto-repair*.
- **Reliability & Fallback Mode:** Otomatis beralih ke *Demo RAG / Fallback* apabila koneksi API atau kuota terkendala, serta menandai pertanyaan di luar cakupan dokumen (*out-of-domain*) untuk eskalasi ke staf admin.
- **Session Caching & Monitoring:** Menyimpan cache pertanyaan berulang untuk menghemat latensi dan token, dilengkapi sidebar monitoring dokumen kebijakan.

## 🛠️ Teknologi yang Digunakan
- **Frontend / UI:** Streamlit + Custom CSS
- **LLM SDK:** Google GenAI (`google-genai` / `gemini-2.5-flash`)
- **Data Validation:** Pydantic & Python-Dotenv

## 🚀 Cara Menjalankan Lokal
1. Clone atau ekstrak folder proyek ini.
2. Buat dan aktifkan virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate