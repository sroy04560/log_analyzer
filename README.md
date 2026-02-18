# Log Analyzer Using RAG

This project provides a log/document analyzer powered by Retrieval-Augmented Generation (RAG) and LangChain. It enables interactive querying and analysis of log files or documents using advanced language models.

## Features
- Analyze logs and documents with LLMs (e.g., GPT-4o-mini)
- Supports PDF, CSV, TXT, and directory inputs
- Uses FAISS for vector search and retrieval
- Interactive chat interface for asking questions about your logs/documents
- Session-based chat history
- Customizable prompts for concise, context-aware answers

## Folder Structure
- `log_analyzer_using_rag.py`: Main script for RAG-based log/document analysis
- `log_analyzer.py`: Additional log analysis utilities
- `.env`: Store your OpenAI API key and other environment variables
- `requirements.txt`: Python dependencies
- `pyproject.toml`: Project metadata
- `.gen_ai/`: Python virtual environment (not tracked by git)

## Setup
1. Clone the repository
2. Create a virtual environment (optional)
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Add your OpenAI API key to `.env`:
   ```env
   OPENAI_API_KEY=your-key-here
   ```

## Usage
Run the main script:
```bash
python log_analyzer_using_rag.py
```

- The script will prompt you to ask questions about your logs/documents.
- Type your question and get concise, context-aware answers.
- Type `exit` or `quit` to stop.

## Supported File Types
- PDF (.pdf)
- CSV (.csv)
- Text (.txt)
- Directories (recursively loads supported files)

## Customization
- Modify the system prompt in `log_analyzer_using_rag.py` for different behaviors
- Add or change document loaders as needed

## Requirements
- Python 3.11+
- OpenAI API key

## License
MIT License

## Credits
- Built with LangChain, FAISS, and OpenAI

---
For questions or contributions, open an issue or submit a pull request.