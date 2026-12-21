# Add an interface language

You can add a language by placing a JSON file in `locales/`. The application discovers it at startup. No Python changes are needed.

## Create the translation

1. Copy `locales/en.json` into the same folder. Name the copy after the language code, for example `pl.json` or `pt-BR.json`. Start with two or three lowercase Latin letters. You can add a region after a hyphen.
2. Set `name` to the language's own name, such as `Polski`, without a flag. In `messages`, translate only the values. Keep the keys and save the file as UTF-8.
3. Keep named placeholders such as `{count}` and `{path}`. You can move them to fit the sentence. Avoid format specifiers and references to object properties.
4. Preserve leading and trailing spaces, line breaks written as `\n`, keyboard shortcuts, file names and patterns such as `*.sqlite`. For MP4 and MKV, give subtitle tracks and burned-in subtitles distinct export labels. The file dialog collapses repeated spaces.

## Translate numbered speakers

The `speakers.label` message controls the label shown in the editor and written to speaker TXT files. For example, a Polish translation could use the following entry.

```json
"speakers.label": "Rozmówca {number}"
```

Use a descriptive prefix followed by a single space and `{number}`. Use single spaces between words. Avoid colons, extra braces and control characters. Keep `{label}` in other messages so the application can insert the complete label.

The editor recognizes numbered labels from all installed translations, plus the built-in English, Russian and Ukrainian labels. It treats an exact label with a positive integer such as `Speaker 1` as a numbered speaker. Choose a different name for a personal voice profile. Keep the translation file installed to read its labels from older TXT files. Existing projects can be opened in another language without converting the database.

## Check the translation

Run the checker from the project root with Python 3.10 or newer. On Windows you can use `python.exe` in place of `python3`.

```bash
python3 -B tools/i18n.py --check
```

The checker compares each catalog with English and uses all three built-in translations to verify placeholders. It reports missing, unknown or duplicate keys, empty strings, invalid placeholders, invalid speaker labels and conflicting export filters. A successful check prints `OK` and exits with code 0. Fix any reported errors and run the command again.

Open **Settings → General → Interface language**, select your language, save and restart the application. Review labels, help, tooltips and editor messages. Open a `*.speakers.txt` file, check the speaker names, export a copy and open it again. The application falls back to English for missing or invalid messages and warns when it skips a malformed JSON file.

## Submit the translation

Add the file to the allowlist in `.gitignore`, for example `!/locales/pl.json`. Alternatively, stage just the file with `git add -f locales/pl.json`. Substitute your own file name.

Include the language name and the check result in your pull request. Submit the translation file and any corresponding change to `.gitignore`. Keep settings, logs, tokens, recordings and projects private.

When adding a new message to the application, use a stable key in the code and add it to `en.json`, `ru.json` and `uk.json`. Keep `locales/` next to `tools/` when updating the application.
