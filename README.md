# Cascade Crest skills

Agent skills from Cascade Crest Research.

| Skill | What it does |
| --- | --- |
| [`introduced-doubt-rate`](introduced-doubt-rate/) | Finds the damaged files among the quantized versions of a language model, before anyone runs long agent evals |

## Use a skill

Give your agent the link to the skill's folder, or install it:

```sh
npx skills add cascade-crest/skills --skill introduced-doubt-rate
```

Each skill is one folder with a `SKILL.md` and everything it needs. It works without the rest of this repository.

## License

MIT. The test texts in `introduced-doubt-rate/assets` come from QuantMark and keep their Apache 2.0 license.
