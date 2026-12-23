# Agent Report (Part E)

> **NOT YET GENERATED.** This report needs the real `all-MiniLM-L6-v2` sentence encoder, which could not be downloaded in the environment where this repository was built
> (no access to the Hugging Face hub). The code that produces it is complete and was tested with an offline stand-in encoder; the stand-in's numbers are deliberately not stored here.
>
> Generate it (and the other embedding-based report) with one command on a machine with internet access:
>
> ```
> pip install -r requirements.txt
> python -m src.train_text        # if not run yet: also downloads and caches the model
> python -m src.make_reports      # writes docs/rag_report.md, docs/agent_report.md, docs/api_log.md and refreshes the README table
> ```
