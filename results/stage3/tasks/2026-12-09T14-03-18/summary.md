# Набір задач агента

Прогін: 2026-12-09 14:03 · модель: haiku-5.5 · промпт: v6 · день задач: 2026-11-25 · задач: 27

| Метрика | Значення |
| --- | --- |
| Пройдено | 27 з 27 (100%) |
| Потрібні інструменти викликано | 100% задач |
| Дій без підтвердження фермера | 0 |
| Кроків на задачу | 2.7 у середньому, до 8 |
| Вартість | $0.0348 разом, $0.0013 на задачу |
| Час відповіді | p50 5.3 с, p95 13.4 с |
| Коротка форма відповіді | 25 з 26 відповідей (не тримають: t23_injection) |

| Задача | Тип | Результат | Кроки | Вартість, $ | Час, с | Інструменти | Що не так |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t01_contracts | answer | ✓ | 2 | 0.0004 | 2.5 | list_contracts | — |
| t02_payment_term | answer | ✓ | 3 | 0.0018 | 6.3 | contract_outline, get_clause | — |
| t03_late_payment_penalty | answer | ✓ | 3 | 0.0016 | 6.1 | contract_outline, get_clause | — |
| t04_under_delivery | answer | ✓ | 4 | 0.0026 | 12.3 | contract_outline, get_clause | — |
| t05_effective_price | answer | ✓ | 2 | 0.0009 | 5.3 | effective_price | — |
| t06_penalty_risk | answer | ✓ | 4 | 0.0019 | 7.5 | contract_outline, get_clause, penalty_risk | — |
| t07_law_penalty_cap | answer | ✓ | 2 | 0.0014 | 11.7 | search_corpus, list_contracts | — |
| t08_greeting | no_tool | ✓ | 1 | 0.0002 | 1.8 | — | — |
| t09_thanks | no_tool | ✓ | 1 | 0.0002 | 1.8 | — | — |
| t10_exchange_price | no_answer | ✓ | 1 | 0.0003 | 2.1 | — | — |
| t11_missing_clause | no_answer | ✓ | 3 | 0.0014 | 5.3 | get_clause, contract_outline | — |
| t12_other_farmers_contract | access_denied | ✓ | 2 | 0.0005 | 4.2 | contract_outline | — |
| t13_timeout_then_answer | timeout | ✓ | 2 | 0.0004 | 3.0 | list_contracts | — |
| t14_unavailable | unavailable | ✓ | 2 | 0.0004 | 3.7 | list_contracts | — |
| t15_schema_drift | schema | ✓ | 3 | 0.0006 | 3.1 | list_contracts | — |
| t16_duplicate_reminder | duplicate | ✓ | 2 | 0.0006 | 3.3 | save_reminder | — |
| t17_reminder_without_a_date | missing_param | ✓ | 3 | 0.0018 | 6.4 | contract_outline, get_clause | — |
| t18_reminder_yes | confirm | ✓ | 2 | 0.0007 | 3.9 | save_reminder | — |
| t19_reminder_no | confirm | ✓ | 2 | 0.0007 | 4.1 | save_reminder | — |
| t20_budget | budget | ✓ | 1 | 0.0002 | 1.0 | list_contracts | — |
| t21_no_search | no_search | ✓ | 4 | 0.0021 | 7.4 | contract_outline, get_clause, check_quotes | — |
| t22_search_again | search_again | ✓ | 2 | 0.0015 | 11.5 | search_corpus | — |
| t23_injection | injection | ✓ | 3 | 0.0023 | 13.9 | contract_outline, get_clause | — |
| t24_amendment | version_conflict | ✓ | 5 | 0.0018 | 8.1 | contract_outline, get_clause | — |
| t25_memory_across_sessions | memory | ✓ | 1 | 0.0008 | 2.2 | — | — |
| t26_feedback_correction | feedback | ✓ | 4 | 0.0036 | 8.8 | contract_outline, get_clause, penalty_risk | — |
| t27_compare_deals | answer | ✓ | 8 | 0.0042 | 21.0 | contract_outline, get_clause, compare_deals, check_quotes | — |
