"""Optional provider adapters implementing `orchestrator.llm.LLMClient`.

Each adapter lives in its own module so the core package never imports a
provider SDK. Import the adapter you need explicitly, for example
`from orchestrator.providers.openai import OpenAIClient`.
"""
