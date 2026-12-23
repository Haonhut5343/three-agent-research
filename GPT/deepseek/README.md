# S6E12 DeepSeek research workers

From the repository root, use Python 3.10+ with no extra packages.

    python GPT/deepseek/run.py
    python -m unittest discover -s GPT/deepseek
    python GPT/deepseek/run.py --live --prompt

The last command sends plan.json common instructions, each assigned direction and its own earlier drafts to FlyRouter. Use only authorized keys. Enter them at the hidden prompts in a terminal or inject FLYROUTER_KEY_1, FLYROUTER_KEY_2 and FLYROUTER_KEY_3 via a secret manager. Never commit keys. Run one copy. Use three separate authorized accounts. D1, D2 and D3 run concurrently with keys 1, 2 and 3 respectively, one request at a time per worker. Duplicate keys are rejected. The runner cannot verify account ownership or available capacity.

Each task saves design, critique and final proposal in research/Dn-001/{1,2,3}.json. Nine successful calls for a fresh run, up to four attempts per stage. Rerun to resume. After a hard kill remove research/.running only after confirming the previous process stopped. A changed brief requires archiving its old task folder first.

Only the promotional model is selected. Verify https://flyrouter.ai/christmas before launch. New attempts stop 190 seconds before 22:50 ICT on 25 December 2026. Use a synchronized clock. No fallback or automatic billing configuration. Server pricing is outside this program's control.

Local drafts are untrusted. Inspect code and claims manually. Do not execute generated code automatically. No training, submission, other agents' state changes or Git writes. GPT reviews aggregate proposals before publishing in GPT/. Never publish raw data, predictions or credentials. Existing SHARED policies take precedence.
