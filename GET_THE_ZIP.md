# Get the zip

1. Download [`ClientError-HAR-Analyzer-files.zip.b64`](./ClientError-HAR-Analyzer-files.zip.b64) (Raw button).
2. Decode to a real zip:

```bash
base64 -d ClientError-HAR-Analyzer-files.zip.b64 > ClientError-HAR-Analyzer-files.zip
```

PowerShell:

```powershell
[IO.File]::WriteAllBytes("ClientError-HAR-Analyzer-files.zip", [Convert]::FromBase64String((Get-Content .\ClientError-HAR-Analyzer-files.zip.b64 -Raw)))
```
