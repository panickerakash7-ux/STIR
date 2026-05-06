# STIR R&Q Automation Agent Setup

STIR can call an external automation agent from the R&Q mode. The app sends a JSON request containing the user's question, client profile, local database snapshot, generated search queries, and source snippets.

## n8n

1. Create a new n8n workflow.
2. Add a Webhook node.
3. Set the HTTP method to `POST`.
4. Set the response mode to return the last node's JSON, or use Respond to Webhook.
5. Add search/research nodes, HTTP Request nodes, AI Agent nodes, or your preferred tools.
6. Return JSON in this shape:

```json
{
  "answer": "Your personalized solution here"
}
```

7. Copy the production webhook URL into STIR: Analyzer -> R&Q -> n8n / Airia automation agent.

## Airia

Use an Airia agent/API endpoint that accepts POST JSON. Configure it to return one of these fields:

- `answer`
- `solution`
- `response`
- `reply`
- `content`
- `output`
- `result`

Paste the endpoint into STIR: Analyzer -> R&Q -> n8n / Airia automation agent.

## Security

STIR does not run arbitrary command-prompt text from the browser. It calls trusted webhook/API URLs with structured JSON. This keeps the local machine and client database safer while still allowing n8n or Airia to perform external research and return a richer answer.
