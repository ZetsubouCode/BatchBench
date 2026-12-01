# Tag Editor tokens

Use the existing Bootstrap/system font stack and shared `--bb-*` variables in
`templates/base.html`. This refinement does not replace the app theme.

| Purpose | Token / existing value |
| --- | --- |
| Page / surface | `--bb-bg` / `--bb-card` |
| Text / supporting text | `--bb-text` / `--bb-muted` |
| Borders / inputs | `--bb-border` / `--bb-input-bd` |
| Primary actions / focus | `--bb-primary` / `--bb-focus` |
| Links | `--bb-link` |
| Ready / resolved step | scoped `--te-success: #a5dfb6` |
| Staging / unsaved / warning | scoped `--te-warning: #ffd18a` |
| Error | scoped `--te-error: #ffb4b4` |
| Active step / valid source drop | scoped `--te-accent: var(--bb-focus)` |
| Control height / spacing | `--te-control-height: 2.25rem` / `--te-gap: .75rem` |

The Guided Tagging modal uses the scoped palette in `static/css/guided_tagging.css`.
Its shell is `#171e27`. Active steps and primary actions are blue. Recommendation
categories use the same palette in Recommended tags and Selected tags. Manual
additions are amber and free additions are slate gray. Muted rose signals clearing
input or removing a selected tag. Completed steps are jade. Status indicators also
use text, checkmarks, numbers, and lock icons.
