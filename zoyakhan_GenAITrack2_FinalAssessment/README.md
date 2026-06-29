# zoyakhan_GenAITrack2_FinalAssessment

Clinical intelligent assistant prototype for a healthcare provider, covering:
1. Advanced Prompt Engineering
2. RAG with LangChain + FAISS
3. Fine-Tuning approach for clinical domain adaptation

## Project Structure
```text
zoyakhan_GenAITrack2_FinalAssessment/
├── README.md
├── FINETUNING_REPORT.md
├── requirements.txt
├── data/
│   ├── clinical_docs.json
│   └── synthetic_clinical_qa.jsonl
├── scripts/
│   └── run_project.ps1
└── src/
    ├── main.py
    ├── prompt_templates.py
    ├── rag_pipeline.py
    └── fine_tuning_approach.py
```

## Quick Start
```powershell
cd C:\zoyakhan_GenAITrack2_FinalAssessment
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_project.ps1"
```

## Running the Application

### Mode A: Interactive chatbot
```powershell
.\.venv\Scripts\python.exe .\src\main.py
```
Then choose `1` for interactive mode.

### Mode B: Full assessment demo
```powershell
.\.venv\Scripts\python.exe .\src\main.py
```
Then choose `2` to run all tasks end-to-end.

### Task-specific scripts
```powershell
.\.venv\Scripts\python.exe .\src\prompt_templates.py
.\.venv\Scripts\python.exe .\src\rag_pipeline.py --query "What are common sepsis red flags in adults?" --specialty emergency --evidence summary --answer-mode retrieve
.\.venv\Scripts\python.exe .\src\fine_tuning_approach.py
```

## Assessment Mapping
- Prompt engineering templates (3): `src\prompt_templates.py`
- RAG with FAISS + query pipeline: `src\rag_pipeline.py`
- Fine-tuning methodology and script example: `src\fine_tuning_approach.py` + `FINETUNING_REPORT.md`

## Prompt Engineering Deliverable
Implemented templates:
1. Specialty-aware clinical reasoning prompt
2. Evidence-style response prompt (summary/guidelines/citations)
3. Safety + uncertainty prompt

Documented rationale includes token strategy, context packing, and reliability controls.

## RAG Deliverable
`src\rag_pipeline.py` pipeline:
1. Load sample clinical snippets
2. Split into chunks
3. Build embeddings (OpenAI if key is set, local hash fallback otherwise)
4. Index in FAISS
5. Retrieve ranked evidence with similarity score
6. Return grounded retrieval summary or LLM synthesis

### Example command
```powershell
.\.venv\Scripts\python.exe .\src\rag_pipeline.py --query "For this diabetic CKD patient on metformin, what medication safety checks should I do?" --specialty nephrology --evidence guidelines --answer-mode retrieve
```

## Fine-Tuning Deliverable
- Report: `FINETUNING_REPORT.md`
- Practical script walkthrough: `src\fine_tuning_approach.py`
- Synthetic dataset: `data\synthetic_clinical_qa.jsonl`

## Chat Commands (Interactive Mode)
- `/help`
- `/settings`
- `/specialty <value>`
- `/evidence <summary|guidelines|citations>`
- `/history <text>`
- `/clearhistory`
- `/exit`

## Strengths and Limitations
### Strengths
- Source-grounded retrieval with ranked evidence
- Dynamic prompts for specialty and evidence-type tailoring
- Offline-compatible fallback mode (no API key required)
- Interactive chatbot + full demo mode for evaluators

### Limitations
- Small synthetic corpus (demo scope)
- Not integrated with real EHR systems
- Fine-tuning requires governance and clinical validation
- Decision support only; final decisions must be made by clinicians

## Safety Notes
- No PHI in sample data
- Always include clinician oversight
- Cite retrieved context and call out uncertainty when evidence is weak

