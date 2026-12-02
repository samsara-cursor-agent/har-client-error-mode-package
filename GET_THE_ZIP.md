# Download the zip

## Easiest (browser)
Open this page and it downloads the zip automatically:

https://samsara-cursor-agent.github.io/har-client-error-mode-package/download-app/

Or open the file directly:

https://github.com/samsara-cursor-agent/har-client-error-mode-package/blob/main/download-app/index.html

Click **Raw**, then save/open the HTML in Chrome — it auto-downloads `ClientError-HAR-Analyzer-files.zip`.

## Alternate (base64)
```bash
curl -L -o ClientError-HAR-Analyzer-files.zip.b64 \
  https://raw.githubusercontent.com/samsara-cursor-agent/har-client-error-mode-package/main/ClientError-HAR-Analyzer-files.zip.b64
base64 -d ClientError-HAR-Analyzer-files.zip.b64 > ClientError-HAR-Analyzer-files.zip
```
