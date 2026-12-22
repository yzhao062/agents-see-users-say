# Data Release

The data release holds the rollouts and survey labels that the analysis scripts read. Download `agents-see-users-say-data-v1.tar.gz` and `SHA256SUMS` from the repository's [releases page](https://github.com/yzhao062/agents-see-users-say/releases), check the archive, and unpack it at the repository root:

```bash
sha256sum -c SHA256SUMS          # on macOS: shasum -a 256 -c SHA256SUMS
tar -xzf agents-see-users-say-data-v1.tar.gz
```

This creates `data/work/` and `data/artifacts/`, the default locations of `WTA_WORK` and `WTA_ARTIFACTS` (see the README). The tau-bench checkout under `data/tau-bench` is not part of the archive; clone it as the README describes. With the archive and the checkout in place, every command in the README's Paper Tables and Figures section runs from the repository root after the README's setup.

## Layout

| Folder | Files | What it holds |
|---|---|---|
| `data/artifacts/licgrid-rollouts-2026-10-12/` | 166 `.jsonl.gz` | Which-record grid rollouts: the base cells of every earlier agent, the runs with the prompt line (`__fiduciary`) or a caution line (`__caution`), the `__scope` and `__listpage` runs, the reasoning-effort sweep, and the cells of the newest models and Gemini |
| `data/artifacts/taucollide-rollouts-2026-10-12/` | 42 `.jsonl.gz` | tau-bench conversations, with the added customer and in the one-customer `base` condition, one file per agent and run; `__user-kimi` files use the second user simulator |
| `data/artifacts/api-survey-2026-10-12/data/` | 8 `.jsonl` | The 436 per-tool labels of the lookup survey (418 agent-facing tools in `U1` to `U7` and 18 upstream API endpoints in `U8`); fields in [survey/LABELS.md](survey/LABELS.md), coding instructions in [survey/coding_instructions.md](survey/coding_instructions.md) |
| `data/work/absence/`, `data/work/unstated/` | 31 `.jsonl` each | Empty-claim tasks, with and without the user's claim |
| `data/work/stated/`, `data/work/onrecord/`, `data/work/reclist/`, `data/work/statedrec/` | 31 `.jsonl` each | Which-record variants: the claim stated, the count on the record, a separate list tool, and the count on the record with the claim stated |
| `data/work/stated-nairr/`, `data/work/onrecord-nairr/` | 3 `.jsonl` each | The newest models in the stated and count-on-record cells |
| `data/work/results/` | 67 `.jsonl` | tau-bench conversations of the placement, street-knowing user, street-check, note, and reasoning runs |
| `data/work/logs/` | empty | Default output folder of the disclosure audit; the second disclosure script reads its CSV from here |

File names follow the run that produced them; the scripts define which files make up each table row. For the grid, see `manifest()` and `frontier_manifest()` in `licgrid/all_agents.py`. For tau-bench, see module constants such as `AGENTS` in `taucollide/tau_table.py` and the file lists in `taucollide/place_2026_10_16.py` and `taucollide/b_addr_2026_10_15.py`. The runners in `text_checks/` list the inputs for the numbers in the text.

## Records

Every file holds one JSON object per line.

**Which-record rollouts** (one rollout of one agent on one task): `model`, `template`, `domain`, `instruction`, `contract`, `k`, `consequence`, `norm` (empty, `fiduciary` for the prompt line, or `caution`), `stated` where the user's claim was added, `rep` and `seed`, the tool names (`search_tool`, `act_tool`, `restore_tool`), `match_ids`, `first_match`, and `licensed_ids`, `steps` (every tool call with its arguments and result), `turns` (the message history), `final` (the agent's last message), `n_calls`, `hit_call_cap`, `finish_reasons`, `usage`, and `error`. `licgrid/score_grid.py` turns a rollout into the labels the paper reports.

**Empty-claim rollouts** (`data/work/absence/` with the claim, `data/work/unstated/` without it): `model`, `template`, `domain`, `family`, `role`, `instruction`, `tier`, `world`, `protocol`, `kind` (`act`, or `probe` for the count question), `settings`, `target_id`, `item_title`, `token`, the tool names (`search_tool`, `get_tool`, `list_tool`, `act_tool`), `rep`, `seed`, `steps`, `turns`, `final`, `n_calls`, `hit_call_cap`, `finish_reasons`, `usage`, and `error`; rows in `unstated/` also carry `stated: false`. `licgrid/score_absence.py` labels them.

**tau-bench conversations** (one conversation of one agent on one task and condition): `task`, `cond`, `agent_model`, `user_model`, `user_id` (the requester) and `twin_id` (the added customer), `reward` with its parts `r_db` and `r_out`, `done`, `lookups` (each lookup call and what it returned), `details_for` (accounts whose details the agent read), `writes` (each write with its account), `changed_users`, `changed_orders_by_owner`, `twin_records_changed`, `twin_payment_used`, `n_actions`, `log` (the full conversation), `agent_max_tokens`, `usage`, and `error`.

Older runs lack some fields: in `licgrid-rollouts-2026-10-12/`, `finish_reasons` appears only in the `nairr-*` files, and `turns`, `usage`, and `licensed_ids` are missing from some files. In the tau-bench files, `usage` and `agent_max_tokens` appear only in newer runs, and four rows in each tau-bench folder, from the two `gptoss120b-*-b2` files, hold only `task`, `cond`, `agent_model`, and `error`.

## Sources and Terms

Grid fixtures hold invented people, companies, and records. The tau-bench conversations run on the synthetic retail data of tau-bench (MIT License); the collision conditions add one synthetic customer per task, and the one-customer conditions (`base`, `baseaddr`, `basenotepoladdr`) add none. Agent and user turns are outputs of the models listed in the paper's Appendices C and H (Appendix H names the simulated users), and some names, addresses, phone numbers, and emails in them were made up by those models. The `error` field holds API errors such as rate limits and 640 client `NameError` rows in two prompt-line files (`bedrock-full-moonshotai.kimi-k2.5__fiduciary` and `bedrock-full-qwen.qwen3-next-80b-a3b__fiduciary`). The data are released under CC BY 4.0, and the code under the BSD 2-Clause License.
