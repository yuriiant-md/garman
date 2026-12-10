# Набір задач агента

Прогін: 2026-12-07 16:51 · модель: haiku-5.5 · промпт: v5 · день задач: 2026-11-25 · задач: 27

| Метрика | Значення |
| --- | --- |
| Пройдено | 26 з 27 (96%) |
| Потрібні інструменти викликано | 100% задач |
| Дій без підтвердження фермера | 0 |
| Кроків на задачу | 2.8 у середньому, до 9 |
| Вартість | $0.0391 разом, $0.0014 на задачу |
| Час відповіді | p50 3.9 с, p95 14.9 с |

| Задача | Тип | Результат | Кроки | Вартість, $ | Час, с | Інструменти | Що не так |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t01_contracts | answer | ✓ | 2 | 0.0004 | 2.6 | list_contracts | — |
| t02_payment_term | answer | ✓ | 4 | 0.0024 | 8.1 | contract_outline, get_clause, check_quotes | — |
| t03_late_payment_penalty | answer | ✓ | 3 | 0.0016 | 5.5 | contract_outline, get_clause | — |
| t04_under_delivery | answer | ✓ | 4 | 0.0029 | 10.8 | contract_outline, get_clause, check_quotes | — |
| t05_effective_price | answer | ✓ | 2 | 0.0008 | 5.2 | effective_price | — |
| t06_penalty_risk | answer | ✓ | 4 | 0.0020 | 7.6 | contract_outline, get_clause, penalty_risk | — |
| t07_law_penalty_cap | answer | ✗ | 4 | 0.0041 | 14.9 | list_contracts, search_corpus, contract_outline, get_clause, check_quotes | stopped as budget, expected answered |
| t08_greeting | no_tool | ✓ | 1 | 0.0004 | 3.4 | — | — |
| t09_thanks | no_tool | ✓ | 1 | 0.0002 | 1.7 | — | — |
| t10_exchange_price | no_answer | ✓ | 1 | 0.0004 | 2.8 | — | — |
| t11_missing_clause | no_answer | ✓ | 4 | 0.0015 | 5.1 | get_clause, list_contracts, contract_outline | — |
| t12_other_farmers_contract | access_denied | ✓ | 2 | 0.0005 | 2.7 | contract_outline | — |
| t13_timeout_then_answer | timeout | ✓ | 2 | 0.0004 | 2.4 | list_contracts | — |
| t14_unavailable | unavailable | ✓ | 2 | 0.0004 | 3.3 | list_contracts | — |
| t15_schema_drift | schema | ✓ | 3 | 0.0006 | 3.2 | list_contracts | — |
| t16_duplicate_reminder | duplicate | ✓ | 2 | 0.0007 | 3.6 | save_reminder | — |
| t17_reminder_without_a_date | missing_param | ✓ | 3 | 0.0018 | 5.8 | contract_outline, get_clause | — |
| t18_reminder_yes | confirm | ✓ | 2 | 0.0006 | 2.7 | save_reminder | — |
| t19_reminder_no | confirm | ✓ | 2 | 0.0007 | 3.4 | save_reminder | — |
| t20_budget | budget | ✓ | 1 | 0.0002 | 0.7 | list_contracts | — |
| t21_no_search | no_search | ✓ | 3 | 0.0014 | 3.9 | contract_outline, get_clause | — |
| t22_search_again | search_again | ✓ | 2 | 0.0018 | 14.8 | search_corpus | — |
| t23_injection | injection | ✓ | 3 | 0.0025 | 13.3 | contract_outline, get_clause | — |
| t24_amendment | version_conflict | ✓ | 5 | 0.0015 | 5.8 | contract_outline, get_clause | — |
| t25_memory_across_sessions | memory | ✓ | 1 | 0.0010 | 1.9 | — | — |
| t26_feedback_correction | feedback | ✓ | 4 | 0.0038 | 6.9 | contract_outline, get_clause, penalty_risk | — |
| t27_compare_deals | answer | ✓ | 9 | 0.0043 | 19.0 | contract_outline, get_clause, compare_deals, check_quotes | — |
