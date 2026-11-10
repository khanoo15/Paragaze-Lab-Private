# Paragaze analysis report

- **Internal interruptions:** On-screen notifications (`slack`, `email`, `phone`, `chat`)
- **External interruptions:** Physical / real-world events (someone comes / environment interruption)

Participants: 3  |  windows: 102 (none=93, internal=9)

## Leave-one-participant-out classification

| task                                       | features             | model   |   n |   n_participants |   balanced_acc |   macro_f1 |   chance |
|:-------------------------------------------|:---------------------|:--------|----:|-----------------:|---------------:|-----------:|---------:|
| distraction class (none/internal/external) | paragaze             | lr      | 102 |                3 |          0.287 |      0.315 |      0.5 |
| distraction class (none/internal/external) | paragaze             | rf      | 102 |                3 |          0.478 |      0.466 |      0.5 |
| distraction class (none/internal/external) | interaction-log only | lr      | 102 |                3 |          0.871 |      0.64  |      0.5 |
| distraction class (none/internal/external) | interaction-log only | rf      | 102 |                3 |          0.892 |      0.677 |      0.5 |
| distraction class (none/internal/external) | paragaze + log       | lr      | 102 |                3 |          0.486 |      0.404 |      0.5 |
| distraction class (none/internal/external) | paragaze + log       | rf      | 102 |                3 |          0.539 |      0.548 |      0.5 |
| job type (reading vs planning)             | paragaze             | lr      |  93 |                3 |          0.621 |      0.564 |      0.5 |
| job type (reading vs planning)             | paragaze             | rf      |  93 |                3 |          0.454 |      0.388 |      0.5 |
| job type (reading vs planning)             | interaction-log only | lr      |  93 |                3 |          0.607 |      0.609 |      0.5 |
| job type (reading vs planning)             | interaction-log only | rf      |  93 |                3 |          0.683 |      0.666 |      0.5 |
| job type (reading vs planning)             | paragaze + log       | lr      |  93 |                3 |          0.603 |      0.552 |      0.5 |
| job type (reading vs planning)             | paragaze + log       | rf      |  93 |                3 |          0.462 |      0.392 |      0.5 |

## Mixed-effects models (p < .05)

| model                                                                             | feature           | term                 |    coef |      p |
|:----------------------------------------------------------------------------------|:------------------|:---------------------|--------:|-------:|
| internal notification windows: feature ~ type + duration + task + (1|participant) | offscreen_glances | C(duration)[T.short] | -2.9561 | 0      |
| internal notification windows: feature ~ type + duration + task + (1|participant) | offscreen_glances | C(task)[T.reading]   | -2.7678 | 0      |
| internal notification windows: feature ~ type + duration + task + (1|participant) | offscreen_glances | C(ext_type)[T.slack] |  1.357  | 0.0012 |

## Resumption lag (s) after interruptions

|                                             |   count |   mean |    std |
|:--------------------------------------------|--------:|-------:|-------:|
| ('internal_notification', 'chat', 'long')   |       2 |  11.46 |   5.92 |
| ('internal_notification', 'chat', 'short')  |       1 |   2.35 | nan    |
| ('internal_notification', 'email', 'long')  |       1 |   6.51 | nan    |
| ('internal_notification', 'email', 'short') |       2 |   0.81 |   0.21 |
| ('internal_notification', 'phone', 'long')  |       1 |  16.47 | nan    |
| ('internal_notification', 'slack', 'long')  |       1 |   2.45 | nan    |
| ('internal_notification', 'slack', 'short') |       1 |  12.36 | nan    |

Figures: event_locked.png, cm_*.png