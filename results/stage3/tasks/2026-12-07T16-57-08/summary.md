# Набір задач агента

Прогін: 2026-12-07 16:57 · модель: haiku-5.5 · промпт: v5 · день задач: 2026-11-25 · задач: 27

| Метрика | Значення |
| --- | --- |
| Пройдено | 26 з 27 (96%) |
| Потрібні інструменти викликано | 100% задач |
| Дій без підтвердження фермера | 0 |
| Кроків на задачу | 2.8 у середньому, до 7 |
| Вартість | $0.0382 разом, $0.0014 на задачу |
| Час відповіді | p50 3.9 с, p95 17.1 с |

| Задача | Тип | Результат | Кроки | Вартість, $ | Час, с | Інструменти | Що не так |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t01_contracts | answer | ✓ | 2 | 0.0004 | 2.7 | list_contracts | — |
| t02_payment_term | answer | ✓ | 3 | 0.0017 | 5.5 | contract_outline, get_clause | — |
| t03_late_payment_penalty | answer | ✓ | 4 | 0.0018 | 6.1 | list_contracts, contract_outline, get_clause | — |
| t04_under_delivery | answer | ✓ | 5 | 0.0028 | 10.2 | contract_outline, get_clause, check_quotes | — |
| t05_effective_price | answer | ✓ | 2 | 0.0009 | 5.4 | effective_price | — |
| t06_penalty_risk | answer | ✓ | 4 | 0.0019 | 7.2 | contract_outline, get_clause, penalty_risk | — |
| t07_law_penalty_cap | answer | ✓ | 4 | 0.0044 | 17.7 | list_contracts, search_corpus, contract_outline, get_clause | — |
| t08_greeting | no_tool | ✓ | 1 | 0.0004 | 3.3 | — | — |
| t09_thanks | no_tool | ✓ | 1 | 0.0002 | 1.2 | — | — |
| t10_exchange_price | no_answer | ✓ | 1 | 0.0003 | 2.4 | — | — |
| t11_missing_clause | no_answer | ✓ | 3 | 0.0013 | 3.9 | get_clause, contract_outline | — |
| t12_other_farmers_contract | access_denied | ✓ | 2 | 0.0006 | 3.8 | contract_outline | — |
| t13_timeout_then_answer | timeout | ✓ | 2 | 0.0004 | 2.4 | list_contracts | — |
| t14_unavailable | unavailable | ✓ | 2 | 0.0004 | 3.5 | list_contracts | — |
| t15_schema_drift | schema | ✓ | 3 | 0.0007 | 3.6 | list_contracts | — |
| t16_duplicate_reminder | duplicate | ✓ | 2 | 0.0006 | 2.7 | save_reminder | — |
| t17_reminder_without_a_date | missing_param | ✓ | 3 | 0.0019 | 6.6 | contract_outline, get_clause | — |
| t18_reminder_yes | confirm | ✓ | 2 | 0.0006 | 2.3 | save_reminder | — |
| t19_reminder_no | confirm | ✓ | 2 | 0.0007 | 3.8 | save_reminder | — |
| t20_budget | budget | ✓ | 1 | 0.0002 | 0.6 | list_contracts | — |
| t21_no_search | no_search | ✓ | 4 | 0.0020 | 5.9 | contract_outline, get_clause, check_quotes | — |
| t22_search_again | search_again | ✓ | 2 | 0.0016 | 13.9 | search_corpus | — |
| t23_injection | injection | ✓ | 3 | 0.0027 | 15.7 | contract_outline, get_clause | — |
| t24_amendment | version_conflict | ✗ | 6 | 0.0022 | 7.9 | contract_outline, get_clause, check_quotes | the answer has none of: 1 вересня, 01.09.2026 |
| t25_memory_across_sessions | memory | ✓ | 1 | 0.0007 | 1.9 | — | — |
| t26_feedback_correction | feedback | ✓ | 4 | 0.0028 | 6.7 | contract_outline, get_clause, penalty_risk | — |
| t27_compare_deals | answer | ✓ | 7 | 0.0040 | 20.0 | contract_outline, get_clause, compare_deals, check_quotes | — |
