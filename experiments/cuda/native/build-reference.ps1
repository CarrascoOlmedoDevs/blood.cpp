# Build the test adapter against exactly the public headers used for b12986.
$ErrorActionPreference="Stop"
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Force build/headers | Out-Null
    $manifest=Get-Content headers.json -Raw | ConvertFrom-Json
    foreach($entry in $manifest.PSObject.Properties) {
        $h=$entry.Name
        if($h -notmatch '^[a-z-]+\.h$'){throw "Unexpected header"}
        $path=if($h -eq 'llama.h'){"include"}else{"ggml/include"}
        $dest="build/headers/$h"
        if(!(Test-Path $dest)){
            Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/ggml-org/llama.cpp/78ab1ed22/$path/$h" -OutFile $dest
        }
        if((Get-FileHash $dest).Hash -ne $entry.Value){throw "Mismatch: $h"}
    }
    clang --driver-mode=g++ -DNOMINMAX -Wno-deprecated-declarations -O2 -std=c++17 -Ibuild/headers reference.cpp -o build/ref.exe
    if($LASTEXITCODE){throw "Reference build failed"}
} finally {Pop-Location}
