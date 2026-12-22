# Survey Coding Instructions

This file reproduces the coding instructions used to construct the per-tool labels in `$WTA_ARTIFACTS/api-survey-2026-10-12/data/U1.jsonl` through `U8.jsonl`, followed by the assigned sources and the pinned repositories/commits (or documentation URLs) covered by each unit.

## Common Prompt

Each unit prompt opened with `Unit id: <U1..U8>` followed by the text below:

```text
You are one unit of a research survey for a paper on LLM agents that use tools. Question: when an agent calls a lookup tool (search, list, find-by-name), how often does the tool return only part of the matching records, and can the agent tell?

For each tool in your assigned sources that searches, lists, or looks records up by a name or filter (skip pure get-by-id tools unless they resolve names), record what the AGENT sees, which is the tool's output after any wrapper code, not the raw upstream API response. Read the implementation code, not only the README. Record the git commit you read.

Write one JSON object per tool, one per line, with exactly these keys:
{"unit": <your unit id>, "source": <"owner/repo@<short commit>" or doc URL>, "server": <server or app name>, "tool": <tool name>,
 "kind": <"search" | "list" | "lookup_by_name" | "other">,
 "can_return_multiple": <true | false>,
 "result_cap": <"none" | "first_match" | "top_k:<k>" | "page:<default page size>" | "unknown">,
 "cap_stated_in_description": <true | false>, "description_quote": <the tool description sentence about results or limits, or "">,
 "agent_visible_signal": <list from ["total_count", "has_more", "next_cursor_or_token", "truncation_notice", "none"]>,
 "more_results_reachable": <"pagination_param" | "limit_param_only" | "query_refinement_only" | "no">,
 "upstream_signal_dropped": <"yes" if the upstream API returns a completeness signal (total, has_more, next token) that this tool's output omits, "no", "na" if there is no upstream API, or "unknown">,
 "evidence": <file path and line numbers, or URL, that support the cap and the signal fields>,
 "notes": <one short sentence>}

Rules:
- Work in your current directory (a scratch directory); clone repositories there with `git clone --depth 1`. Never modify any other directory, never commit or push anything.
- Mark "unknown" rather than guessing. A default page size counts as a cap even if a parameter can raise it.
- Write all lines in one write to the data file named below, then reply with a summary: number of tools recorded, how many have a cap, how many of the capped ones show the agent no completeness signal ("none"), how many state the cap in the description, and any source you could not read.
```

Each unit prompt then specified:

```text
Data file (write here, one write): <data directory>/U<unit>.jsonl
```

followed by the `Assigned sources:` section for that unit.

## Per-Unit Assigned Sources and Covered Commits

### Unit U1

Assigned sources:
> The official Model Context Protocol reference servers: https://github.com/modelcontextprotocol/servers (current) and https://github.com/modelcontextprotocol/servers-archived (archived servers such as github, gitlab, slack, gdrive, postgres, sqlite, brave-search, google-maps, sentry, redis, everart, aws-kb-retrieval). Cover every server's lookup tools.

Sources covered in `U1.jsonl` (41 tools):
- `modelcontextprotocol/servers@bbb701e` (13 tools)
- `modelcontextprotocol/servers-archived@9be4674` (28 tools)

### Unit U2

Assigned sources:
> GitHub's official MCP server: https://github.com/github/github-mcp-server (Go). Cover every search_* and list_* tool and any tool that finds items by name, and check how pagination parameters and totals are passed to the agent.

Sources covered in `U2.jsonl` (41 tools):
- `github/github-mcp-server@eb47a99` (41 tools)

### Unit U3

Assigned sources:
> Productivity and project-management MCP servers: https://github.com/makenotion/notion-mcp-server ; https://github.com/sooperset/mcp-atlassian (Jira and Confluence) ; a widely used Linear MCP server (for example https://github.com/tacticlaunch/mcp-linear or https://github.com/jerhadf/linear-mcp-server) ; a widely used Asana MCP server (for example https://github.com/roychri/mcp-server-asana).

Sources covered in `U3.jsonl` (51 tools):
- `jerhadf/linear-mcp-server@5e2cb62` (2 tools)
- `makenotion/notion-mcp-server@730ae78` (6 tools)
- `roychri/mcp-server-asana@c4508aa` (12 tools)
- `sooperset/mcp-atlassian@0a5d242` (31 tools)

### Unit U4

Assigned sources:
> Communication and office MCP servers: https://github.com/korotovsky/slack-mcp-server ; https://github.com/taylorwilsdon/google_workspace_mcp (Gmail, Calendar, Drive, Docs, Sheets) ; https://github.com/softeria/ms-365-mcp-server (Outlook mail, calendar, OneDrive, Teams).

Sources covered in `U4.jsonl` (80 tools):
- `korotovsky/slack-mcp-server@b88c0de` (10 tools)
- `softeria/ms-365-mcp-server@ed167f2` (54 tools)
- `taylorwilsdon/google_workspace_mcp@7897304` (16 tools)

### Unit U5

Assigned sources:
> Commerce and payments agent toolkits and MCP servers: https://github.com/stripe/agent-toolkit ; https://github.com/paypal/agent-toolkit ; https://github.com/square/square-mcp-server ; a widely used Shopify Admin MCP server (for example https://github.com/GeLi2001/shopify-mcp).

Sources covered in `U5.jsonl` (27 tools):
- `GeLi2001/shopify-mcp@c90faaf` (11 tools)
- `paypal/agent-toolkit@a3aa963` (6 tools)
- `square/square-mcp-server@9aeafc9` (1 tool)
- `stripe/agent-toolkit@72d20b9` (9 tools)

### Unit U6

Assigned sources:
> CRM, support and data MCP servers: a widely used Salesforce MCP server (for example https://github.com/tsmztech/mcp-server-salesforce) ; a widely used HubSpot MCP server (for example https://github.com/peakmojo/mcp-hubspot) ; a widely used Zendesk MCP server (for example https://github.com/reminia/zendesk-mcp-server) ; https://github.com/supabase-community/supabase-mcp.

Sources covered in `U6.jsonl` (32 tools):
- `peakmojo/mcp-hubspot@4a8345f` (7 tools)
- `reminia/zendesk-mcp-server@806d1ca` (2 tools)
- `supabase-community/supabase-mcp@8a26508` (15 tools)
- `tsmztech/mcp-server-salesforce@83ac9b9` (8 tools)

### Unit U7

Assigned sources:
> Tool sets of agent benchmarks: https://github.com/sierra-research/tau-bench and https://github.com/sierra-research/tau2-bench (airline, retail, telecom tools) ; https://github.com/StonyBrookNLP/appworld (app APIs; check page_limit and page_index) ; https://github.com/apple/ToolSandbox ; the Berkeley Function Calling Leaderboard multi-turn tool classes in https://github.com/ShishirPatil/gorilla (berkeley-function-call-leaderboard). For benchmarks, upstream_signal_dropped is "na".

Sources covered in `U7.jsonl` (146 tools):
- `ShishirPatil/gorilla@6ea5797` (33 tools)
- `StonyBrookNLP/appworld@42b5bcf` (91 tools)
- `apple/ToolSandbox@c8571d7` (7 tools)
- `sierra-research/tau-bench@59a200c` (6 tools)
- `sierra-research/tau2-bench@4ce7c03` (9 tools)

### Unit U8

Assigned sources:
> Upstream REST APIs that agent tools wrap. For each, read the official API reference for its main search or list endpoint and record the default and maximum page size and the completeness signal it returns (total count, has_more, next page token or cursor, Link header): Gmail users.messages.list, Google Calendar events.list, Google Drive files.list, Slack conversations.history and search.messages, Stripe list endpoints (for example customers.list and customers.search), GitHub REST search/issues and list issues, Jira Cloud search (JQL), Notion databases query and search, HubSpot CRM search, Salesforce SOQL query, Shopify Admin GraphQL connections, Zendesk search, Microsoft Graph messages list, Linear GraphQL connections. Use kind "list" or "search", server = the API name, tool = the endpoint, upstream_signal_dropped = "na", and put the doc URL in evidence.

Sources covered in `U8.jsonl` (18 endpoints):
- `https://api.slack.com/methods/conversations.history` (1)
- `https://api.slack.com/methods/search.messages` (1)
- `https://developer.atlassian.com/cloud/jira/platform/rest/v3/api-group-issue-search/#api-rest-api-3-search-post` (1)
- `https://developer.salesforce.com/docs/atlas.en-us.api_rest.meta/api_rest/resources_query.htm` (1)
- `https://developer.zendesk.com/api-reference/ticketing/ticket-management/search/` (1)
- `https://developers.google.com/calendar/api/v3/reference/events/list` (1)
- `https://developers.google.com/drive/api/reference/rest/v3/files/list` (1)
- `https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages/list` (1)
- `https://developers.hubspot.com/docs/api/crm/search` (1)
- `https://developers.linear.app/docs/graphql/working-with-the-graphql-api/pagination` (1)
- `https://developers.notion.com/reference/post-database-query` (1)
- `https://developers.notion.com/reference/post-search` (1)
- `https://docs.github.com/rest/issues/issues#list-repository-issues` (1)
- `https://docs.github.com/rest/search/search#search-issues-and-pull-requests` (1)
- `https://learn.microsoft.com/en-us/graph/api/user-list-messages` (1)
- `https://shopify.dev/docs/api/usage/pagination-graphql` (1)
- `https://stripe.com/docs/api/customers/list` (1)
- `https://stripe.com/docs/api/customers/search` (1)
