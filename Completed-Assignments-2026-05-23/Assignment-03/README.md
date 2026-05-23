# Assignment 03: Multimodal AI Exploration + Web App

## What is included
- `app.py`: Streamlit web app with 6 modality workflows.
- `requirements.txt`: Dependencies for this assignment.
- `Assignment.pdf`: Original assignment prompt.

## Modalities implemented
1. Text -> Text (DistilGPT2)
2. Text -> Image (Pollinations API)
3. Image -> Text (BLIP captioning)
4. Text -> Audio (gTTS)
5. Audio -> Text (Whisper Tiny)
6. Video -> Text (Frame extraction + BLIP captions)

## Run instructions
```bash
pip install -r requirements.txt
streamlit run app.py
```

## API keys (optional)
This project works without API keys in its current local-model setup.

If you switch to provider APIs (OpenAI/Gemini/Claude/Groq), add keys in one of these places:

1. `.env` file in this folder
2. `.streamlit/secrets.toml` for Streamlit deployments

Example `.env`:
```env
OPENAI_API_KEY=your_openai_key
GOOGLE_API_KEY=your_google_key
ANTHROPIC_API_KEY=your_anthropic_key
GROQ_API_KEY=your_groq_key
```

## Notes
- First run may download models and can take time.
- Text -> Image uses a public API endpoint.
- Video -> Text summarizes key frames (visual summary), not speech transcription.
