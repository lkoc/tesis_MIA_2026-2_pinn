[CmdletBinding()]
param(
    [string]$PdfPath = "c:\usr\ths_mia_fiis\tesis_MIA_2026-2_pinn\plan_tesis_final\plan_corto\plan_tesis_cables_pinn.pdf",
    [string]$Endpoint = "https://api.sloptotal.com",
    [string]$OutputDir = "c:\usr\ths_mia_fiis\tesis_MIA_2026-2_pinn\plan_tesis_final\plan_corto\diagnostico_sloptotal",
    [int]$TargetWords = 600,
    [int]$MinimumWords = 120,
    [int]$MaxCharactersPerCall = 4000,
    [switch]$Resume,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-WordCount([string]$Text) {
    $matches = [regex]::Matches($Text, "\S+")
    return $matches.Count
}

function ConvertTo-CleanText([string]$Text) {
    $clean = $Text -replace "\r\n", "`n"
    $clean = $clean -replace "\r", "`n"
    $clean = $clean -replace "\f", "`n"
    $clean = $clean -replace "(?m)-\r?\n", ""
    $clean = $clean -replace "(?m)^\s*[0-9ivxlcdmIVXLCDm]+\s*$", ""
    $clean = $clean -replace "\n{3,}", "`n`n"
    return $clean.Trim()
}

function ConvertFrom-LaTeX([string]$Source) {
    $text = $Source -replace '(?m)^\s*%.*$', ''

    $removeEnvironments = @('tikzpicture', 'figure', 'table', 'tabular', 'tabularx', 'longtable', 'formula', 'equation', 'align', 'aligned', 'axis', 'groupplot')
    foreach ($environment in $removeEnvironments) {
        $text = [regex]::Replace($text, "(?ms)\\\\begin\\{$([regex]::Escape($environment))\\}.*?\\\\end\\{$([regex]::Escape($environment))\\}", ' ')
    }

    $text = [regex]::Replace($text, '(?ms)\\begin\{procedure\}(.*?)\\end\{procedure\}', '$1')
    $text = [regex]::Replace($text, '(?ms)\\begin\{enumerate\}(?:\[[^\]]*\])?(.*?)\\end\{enumerate\}', '$1')
    $text = [regex]::Replace($text, '(?ms)\\begin\{description\}(.*?)\\end\{description\}', '$1')

    $text = $text -replace '(?ms)\\begin\{[^}]+\}(?:\[[^\]]*\])?', ''
    $text = $text -replace '(?ms)\\end\{[^}]+\}', ''

    $text = [regex]::Replace($text, '\\(?:chapter|section|subsection|subsubsection)\*?\{([^{}]+)\}', '$1')
    $text = [regex]::Replace($text, '\\(?:textit|textbf|emph)\{([^{}]+)\}', '$1')

    $text = [regex]::Replace($text, '\\(?:textcite|parencite|parencites)(?:\[[^\]]*\])*(?:\{[^{}]*\})+', ' ')
    $text = [regex]::Replace($text, '\\(?:textcite|parencite|parencites)(?:\{[^{}]*\})+', ' ')
    $text = [regex]::Replace($text, '\\(?:textcite|parencite|parencites)[^\s]*', ' ')

    $text = [regex]::Replace($text, '\\label\{[^{}]*\}', '')
    $text = [regex]::Replace($text, '\\(?:ref|pageref|caption)(?:\[[^\]]*\])?\{[^{}]*\}', ' ')
    $text = [regex]::Replace($text, '\\SI\{([^{}]+)\}\{([^{}]+)\}', '$1')

    $text = $text.Replace('\item[', "`n")
    $text = $text.Replace('\item', "`n")
    $text = $text -replace '\\item', "`n"
    $text = $text -replace '\\includegraphics(?:\[[^\]]*\])?\{[^{}]+\}', ''
    $text = $text -replace '\\(?:thispagestyle|centering|scriptsize|footnotesize|tiny|small|normalsize|providecommand|caption|label|setlength|addbibresource)', ''

    $text = $text -replace '\\Tmax', 'Tmáx'
    $text = $text -replace '\\Imax', 'Imáx'
    $text = $text -replace '\\kx', 'k(x,y)'
    $text = $text -replace '\\pct', '%'
    $text = $text -replace '\\mega', 'M'
    $text = $text -replace '\\kilo', 'k'
    $text = $text -replace '\\ampere', 'A'
    $text = $text -replace '\\kelvin', 'K'

    $text = $text -replace '\\\\', "`n"
    $text = $text -replace '\$+', ' '
    $text = $text -replace '\\left|\\right|\\nabla|\\partial|\\cdot|\\rho|\\alpha|\\delta|\\varepsilon|\\pi|\\mathcal\{[^{}]*\}|\\mathrm\{([^{}]*)\}', '$1'
    $text = [regex]::Replace($text, '\\[A-Za-z]+', ' ')
    $text = $text -replace '[{}]', ' '
    $text = $text -replace '[\[\]]', ' '
    $text = $text -replace '&', ' '
    $text = $text -replace '_\{[^}]+\}|_[A-Za-z0-9]+', ' '
    $text = $text -replace '\^\{[^}]+\}|\^[A-Za-z0-9]+', ' '
    $text = $text -replace '[ \t]{2,}', ' '
    $text = $text -replace '\n{3,}', "`n`n"
    return $text.Trim()
}

function Split-TextByCharacterLimit([string]$Text, [int]$Limit, [int]$MinimumPieceWords = 120) {
    if ($Text.Length -le $Limit) { return @($Text) }

    $pieces = [System.Collections.Generic.List[string]]::new()
    $sentences = [regex]::Split($Text, '(?<=[.!?])\s+')
    $buffer = ''

    foreach ($sentence in $sentences) {
        $sentence = $sentence.Trim()
        if (-not $sentence) { continue }

        $candidate = if ($buffer) { $buffer + ' ' + $sentence } else { $sentence }
        if ($candidate.Length -le $Limit) {
            $buffer = $candidate
            continue
        }

        if ($buffer) {
            $pieces.Add($buffer)
            $buffer = ''
        }

        if ($sentence.Length -le $Limit) {
            $buffer = $sentence
            continue
        }

        foreach ($word in ($sentence -split '\s+')) {
            $wordCandidate = if ($buffer) { $buffer + ' ' + $word } else { $word }
            if ($wordCandidate.Length -le $Limit) {
                $buffer = $wordCandidate
            } else {
                if ($buffer) { $pieces.Add($buffer) }
                if ($word.Length -le $Limit) {
                    $buffer = $word
                } else {
                    for ($start = 0; $start -lt $word.Length; $start += $Limit) {
                        $length = [Math]::Min($Limit, $word.Length - $start)
                        $pieces.Add($word.Substring($start, $length))
                    }
                    $buffer = ''
                }
            }
        }
    }

    if ($buffer) { $pieces.Add($buffer) }

    if ($pieces.Count -gt 1 -and (Get-WordCount $pieces[$pieces.Count - 1]) -lt $MinimumPieceWords) {
        $combined = $pieces[$pieces.Count - 2] + ' ' + $pieces[$pieces.Count - 1]
        $target = [int][Math]::Ceiling($combined.Length / 2.0)
        $splitAt = $combined.LastIndexOf(' ', $target)
        if ($splitAt -lt 1) { $splitAt = $combined.IndexOf(' ', $target) }
        if ($splitAt -gt 0 -and $splitAt -le $Limit -and $combined.Length - $splitAt - 1 -le $Limit) {
            $pieces.RemoveRange($pieces.Count - 2, 2)
            $pieces.Add($combined.Substring(0, $splitAt).Trim())
            $pieces.Add($combined.Substring($splitAt + 1).Trim())
        }
    }

    return @($pieces)
}

function Get-JsonProperty($Object, [string[]]$Names) {
    if ($null -eq $Object) { return $null }
    foreach ($name in $Names) {
        $property = $Object.PSObject.Properties[$name]
        if ($property) { return $property.Value }
    }
    return $null
}

function Get-OverallScore($Object) {
    $score = Get-JsonProperty $Object @('overall_score', 'overall', 'score')
    if ($null -eq $score) {
        $nested = Get-JsonProperty $Object @('text', 'result', 'data')
        $score = Get-JsonProperty $nested @('overall_score', 'score')
    }
    if ($null -ne $score) {
        try { return [double]$score } catch { return $null }
    }
    return $null
}

function Get-JsonInvoke {
    param(
        [string]$Method,
        [string]$Uri,
        [object]$Body = $null,
        [int]$TimeoutSeconds = 300
    )

    if ($null -eq $Body) {
        return Invoke-RestMethod -Uri $Uri -Method $Method -TimeoutSec $TimeoutSeconds
    }

    $requestPath = Join-Path $OutputDir ('request-{0}.json' -f ([guid]::NewGuid().ToString('N')))
    $jsonBody = $Body | ConvertTo-Json -Depth 20 -Compress
    $utf8WithoutBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($requestPath, $jsonBody, $utf8WithoutBom)
    try {
        $response = & curl.exe --silent --show-error --fail-with-body --retry 3 --retry-delay 5 --retry-all-errors --max-time $TimeoutSeconds -H 'Content-Type: application/json; charset=utf-8' --data-binary "@$requestPath" $Uri
        if ($LASTEXITCODE -ne 0) {
            throw "La llamada HTTP falló para $Uri (curl $LASTEXITCODE): $response"
        }
        return $response | ConvertFrom-Json
    }
    finally {
        Remove-Item -LiteralPath $requestPath -Force -ErrorAction SilentlyContinue
    }
}

function Wait-SlopReport {
    param(
        [Parameter(Mandatory)]$InitialResponse,
        [Parameter(Mandatory)][string]$Endpoint,
        [int]$MaxAttempts = 80,
        [int]$DelaySeconds = 5
    )

    $response = $InitialResponse
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        $status = Get-JsonProperty $response @('status')
        $ticket = Get-JsonProperty $response @('ticket_id', 'ticketId', 'id')

        if ($status -eq 'queued' -and $ticket) {
            Write-Host "Esperando cola: ticket $ticket (intento $attempt/$MaxAttempts)..." -ForegroundColor Yellow
            Start-Sleep -Seconds $DelaySeconds
            $response = Get-JsonInvoke -Method Get -Uri "$Endpoint/api/queue/ticket/$ticket" -TimeoutSeconds 60
            continue
        }

        if ($status -eq 'started' -and $ticket) {
            Write-Host "Esperando ejecución: ticket $ticket (intento $attempt/$MaxAttempts)..." -ForegroundColor Yellow
            Start-Sleep -Seconds $DelaySeconds
            $response = Get-JsonInvoke -Method Get -Uri "$Endpoint/api/queue/ticket/$ticket" -TimeoutSeconds 60
            continue
        }

        $overall = Get-OverallScore $response
        if ($null -ne $overall) { return $response }

        $engineResults = Get-JsonProperty $response @('engine_results', 'engines', 'results')
        if ($null -ne $engineResults) { return $response }

        if ($ticket -and $status -match '^(pending|running|processing|accepted)$') {
            Start-Sleep -Seconds $DelaySeconds
            $response = Get-JsonInvoke -Method Get -Uri "$Endpoint/api/queue/ticket/$ticket" -TimeoutSeconds 60
            continue
        }

        return $response
    }

    throw "SlopTotal no devolvió el reporte completo después de $MaxAttempts intentos."
}

function Invoke-SlopAnalyze {
    param(
        [Parameter(Mandatory)][string]$Text,
        [Parameter(Mandatory)][string]$Endpoint,
        [Parameter(Mandatory)][string]$Kind
    )

    $body = @{ text = $Text }
    $initial = Get-JsonInvoke -Method Post -Uri "$Endpoint/api/$Kind" -Body $body -TimeoutSeconds 120
    if ($Kind -eq 'analyze') {
        return Wait-SlopReport -InitialResponse $initial -Endpoint $Endpoint
    }
    return $initial
}

if (-not (Test-Path -LiteralPath $PdfPath)) {
    throw "No existe el PDF: $PdfPath"
}
if (-not (Get-Command pdftotext -ErrorAction SilentlyContinue)) {
    throw 'No se encontró pdftotext. Instale Poppler o agregue su ejecutable al PATH.'
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $OutputDir 'results') | Out-Null

$visibleTextPath = Join-Path $OutputDir 'pdf-visible.txt'
& pdftotext -layout -enc UTF-8 $PdfPath $visibleTextPath
if ($LASTEXITCODE -ne 0) {
    throw 'Falló pdftotext al extraer el texto visible del PDF.'
}

$visibleText = Get-Content -LiteralPath $visibleTextPath -Raw -Encoding UTF8
$cleanWhole = ConvertTo-CleanText $visibleText
$chapterPattern = '(?m)^\s*CAP[^\r\n]{1,6}LO\s+([1-5])\.\s+(.+?)\s*$'
$chapterMatches = [regex]::Matches($cleanWhole, $chapterPattern)
if ($chapterMatches.Count -ne 5) {
    throw "Se esperaban 5 capítulos visibles y se encontraron $($chapterMatches.Count)."
}

$chapters = [System.Collections.Generic.List[object]]::new()
for ($index = 0; $index -lt $chapterMatches.Count; $index++) {
    $match = $chapterMatches[$index]
    $end = if ($index + 1 -lt $chapterMatches.Count) {
        $chapterMatches[$index + 1].Index
    } else {
        $references = [regex]::Match($cleanWhole.Substring($match.Index), '(?m)^\s*REFERENCIAS\s*$')
        if (-not $references.Success) {
            $cleanWhole.Length
        } else {
            $match.Index + $references.Index
        }
    }

    $chapterText = $cleanWhole.Substring($match.Index, $end - $match.Index)
    $chapterText = $chapterText -replace $chapterPattern, ''
    $chapterText = ConvertTo-CleanText $chapterText
    if ($chapterText -match '\\(?:chapter|section|subsection|subsubsection|begin|end|ref|label|cite|textcite|parencite)\b') {
        throw 'La extracción PDF contiene comandos LaTeX internos; se detuvo antes de crear chunks.'
    }

    $chapters.Add([pscustomobject]@{
        Number = [int]$match.Groups[1].Value
        Title = $match.Groups[2].Value.Trim()
        SourcePath = $PdfPath
        Text = $chapterText
    })
}

$chunks = [System.Collections.Generic.List[object]]::new()
foreach ($chapter in $chapters) {
    $paragraphs = [regex]::Split($chapter.Text, '(?m)(?:\r?\n){2,}')
    $buffer = New-Object System.Collections.Generic.List[string]
    $sectionTitle = $chapter.Title

    foreach ($paragraph in $paragraphs) {
        $normalized = (($paragraph -split "`n") | ForEach-Object { $_.Trim() } | Where-Object { $_ }) -join ' '
        $normalized = $normalized -replace '\s+', ' '
        $normalized = $normalized.Trim()
        if (-not $normalized) { continue }

        if ($normalized -match '^CAP[^\r\n]{1,6}LO\s+') { continue }
        if ($normalized -match '^Tabla\s+[A-Z0-9\.]+|^Figura\s+[A-Z0-9\.]+|^Fuente:\s*|^Hito\s+Fecha|^Rubro\s+Concepto|^Fase\s+Actividad') { continue }

        $wordCount = Get-WordCount $normalized
        $isHeading = (
            $wordCount -le 12 -and
            $normalized -match '^\d+\.\d+(?:\.\d+)*\s+.+$'
        )
        if ($isHeading) {
            $sectionTitle = $normalized
            continue
        }

        if ($wordCount -lt 4) { continue }

        $columnSeparators = [regex]::Matches($paragraph, '\S[ ]{3,}\S').Count
        $digitCount = [regex]::Matches($normalized, '[0-9]').Count
        $digitRatio = if ($normalized.Length -gt 0) { $digitCount / [double]$normalized.Length } else { 0 }
        $hasSentenceEnd = $normalized -match '[.!?](?:\s|$)'
        $looksLikeStructuredBlock = $columnSeparators -ge 2 -or ($digitRatio -gt 0.12 -and $wordCount -lt 120)
        $looksLikeLabelBlock = -not $hasSentenceEnd -and $wordCount -le 12
        if ($looksLikeStructuredBlock -or $looksLikeLabelBlock) { continue }

        $buffer.Add($normalized)
        $bufferWords = Get-WordCount (($buffer -join ' '))

        if ($bufferWords -ge $TargetWords) {
            $text = $buffer -join ' '
            $chunkIndex = $chunks.Count + 1
            $chunks.Add([pscustomobject]@{
                id = ('{0:D2}-{1:D2}' -f $chapter.Number, $chunkIndex)
                chapter = $chapter.Number
                chapter_title = $chapter.Title
                section = $sectionTitle
                text = $text
                words = Get-WordCount $text
                excerpt = ([string]$text.Substring(0, [Math]::Min(220, $text.Length)).Trim() + '...')
            })
            $buffer.Clear()
        }
    }

    if ($buffer.Count -gt 0) {
        $text = $buffer -join ' '
        $chunkWords = Get-WordCount $text
        if ($chunkWords -ge $MinimumWords -or $chunks.Count -eq 0) {
            $chunkIndex = $chunks.Count + 1
            $chunks.Add([pscustomobject]@{
                id = ('{0:D2}-{1:D2}' -f $chapter.Number, $chunkIndex)
                chapter = $chapter.Number
                chapter_title = $chapter.Title
                section = $sectionTitle
                text = $text
                words = $chunkWords
                excerpt = ([string]$text.Substring(0, [Math]::Min(220, $text.Length)).Trim() + '...')
            })
        }
    }
}

if ($chunks.Count -eq 0) { throw 'No se generaron chunks narrativos.' }

$characterSafeChunks = [System.Collections.Generic.List[object]]::new()
foreach ($chunk in $chunks) {
    $pieces = Split-TextByCharacterLimit -Text $chunk.text -Limit $MaxCharactersPerCall -MinimumPieceWords $MinimumWords
    foreach ($piece in $pieces) {
        $piece = $piece.Trim()
        if (-not $piece) { continue }
        if ($piece.Length -gt $MaxCharactersPerCall) {
            throw ('Chunk excede el límite duro de caracteres: {0} > {1}.' -f $piece.Length, $MaxCharactersPerCall)
        }
        $pieceIndex = $characterSafeChunks.Count + 1
        $characterSafeChunks.Add([pscustomobject]@{
            id = ('{0:D2}-{1:D2}' -f $chunk.chapter, $pieceIndex)
            chapter = $chunk.chapter
            chapter_title = $chunk.chapter_title
            section = $chunk.section
            text = $piece
            words = Get-WordCount $piece
            characters = $piece.Length
            excerpt = ([string]$piece.Substring(0, [Math]::Min(220, $piece.Length)).Trim() + '...')
        })
    }
}
$chunks = $characterSafeChunks

$chunkManifest = [pscustomobject]@{
    generated_at = (Get-Date).ToString('s')
    source_pdf = $PdfPath
    endpoint = $Endpoint
    target_words = $TargetWords
    maximum_characters_per_call = $MaxCharactersPerCall
    chunk_count = $chunks.Count
    total_words = (($chunks | ForEach-Object { $_.words }) | Measure-Object -Sum).Sum
    chunks = $chunks | ForEach-Object {
        [pscustomobject]@{
            id = $_.id
            chapter = $_.chapter
            chapter_title = $_.chapter_title
            section = $_.section
            words = $_.words
            characters = $_.characters
            excerpt = $_.excerpt
        }
    }
}

$chunkManifest | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 (Join-Path $OutputDir 'chunks-manifest.json')
$chunks | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 (Join-Path $OutputDir 'chunks.json')

Write-Host "Chunks preparados: $($chunks.Count); palabras: $($chunkManifest.total_words)" -ForegroundColor Green
foreach ($chunk in $chunks) {
    Write-Host ('{0} | C{1} | {2} palabras | {3} caracteres | {4}' -f $chunk.id, $chunk.chapter, $chunk.words, $chunk.characters, $chunk.section)
}

if ($DryRun) {
    Write-Host 'Modo DryRun: no se envió texto a SlopTotal.' -ForegroundColor Yellow
    exit 0
}

$health = Get-JsonInvoke -Method Get -Uri "$Endpoint/health" -TimeoutSeconds 30
if ((Get-JsonProperty $health @('status')) -ne 'healthy') {
    throw 'SlopTotal no está saludable.'
}

$rawResults = [System.Collections.Generic.List[object]]::new()
foreach ($chunk in $chunks) {
    if ([string]::IsNullOrWhiteSpace($chunk.text) -or $chunk.words -lt 50) {
        continue
    }
    if ($chunk.text.Length -gt $MaxCharactersPerCall) {
        throw ('El chunk {0} excede {1} caracteres ({2}).' -f $chunk.id, $MaxCharactersPerCall, $chunk.text.Length)
    }

    $fullPath = Join-Path $OutputDir ('results/{0}.full.json' -f $chunk.id)
    $paragraphPath = Join-Path $OutputDir ('results/{0}.paragraph.json' -f $chunk.id)
    if ($Resume -and (Test-Path -LiteralPath $fullPath) -and (Test-Path -LiteralPath $paragraphPath)) {
        Write-Host ('Reutilizando chunk {0}...') -ForegroundColor DarkCyan
        $full = Get-Content -LiteralPath $fullPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $paragraph = Get-Content -LiteralPath $paragraphPath -Raw -Encoding UTF8 | ConvertFrom-Json
    } else {
        Write-Host ('Analizando chunk {0} ({1} palabras, {2} caracteres)...' -f $chunk.id, $chunk.words, $chunk.text.Length) -ForegroundColor Cyan
        $full = Invoke-SlopAnalyze -Text $chunk.text -Endpoint $Endpoint -Kind 'analyze'
        $paragraph = Invoke-SlopAnalyze -Text $chunk.text -Endpoint $Endpoint -Kind 'paragraph-score'

        $fullJson = $full | ConvertTo-Json -Depth 30
        $paragraphJson = $paragraph | ConvertTo-Json -Depth 30
        Set-Content -Encoding UTF8 -LiteralPath $fullPath -Value $fullJson
        Set-Content -Encoding UTF8 -LiteralPath $paragraphPath -Value $paragraphJson
    }

    $score = Get-OverallScore $full
    $rawResults.Add([pscustomobject]@{
        id = $chunk.id
        chapter = $chunk.chapter
        chapter_title = $chunk.chapter_title
        section = $chunk.section
        words = $chunk.words
        excerpt = $chunk.excerpt
        overall_score = $score
        verdict = Get-JsonProperty $full @('overall_verdict', 'verdict', 'label')
        confidence = Get-JsonProperty $full @('confidence')
        full_report = $full
        paragraph_report = $paragraph
    })
}

if ($rawResults.Count -eq 0) { throw 'No se obtuvo ningún puntaje.' }

$scores = @($rawResults | Where-Object { $null -ne $_.overall_score } | ForEach-Object { [double]$_.overall_score })
if ($scores.Count -eq 0) { throw 'Las respuestas no contienen overall_score.' }

$weightedTotal = 0.0
$totalWords = 0
foreach ($row in $rawResults) {
    if ($null -ne $row.overall_score) {
        $weightedTotal += ([double]$row.overall_score * [int]$row.words)
        $totalWords += [int]$row.words
    }
}
$weightedAverage = if ($totalWords -gt 0) { $weightedTotal / $totalWords } else { $null }
$simpleAverage = ($scores | Measure-Object -Average).Average
$median = if ($scores.Count -gt 0) {
    $ordered = @($scores | Sort-Object)
    if ($ordered.Count % 2 -eq 1) { [double]$ordered[[Math]::Floor($ordered.Count / 2)] }
    else { ([double]$ordered[$ordered.Count / 2 - 1] + [double]$ordered[$ordered.Count / 2]) / 2 }
} else { $null }
$rangeMin = ($scores | Measure-Object -Minimum).Minimum
$rangeMax = ($scores | Measure-Object -Maximum).Maximum
$stdDev = if ($scores.Count -gt 1) {
    $mean = $simpleAverage
    [Math]::Sqrt((($scores | ForEach-Object { [Math]::Pow([double]$_ - $mean, 2) } | Measure-Object -Sum).Sum) / ($scores.Count - 1))
} else { 0 }

$summary = [pscustomobject]@{
    generated_at = (Get-Date).ToString('s')
    source_pdf = $PdfPath
    endpoint = $Endpoint
    maximum_characters_per_call = $MaxCharactersPerCall
    chunk_count = $rawResults.Count
    total_words_scored = $totalWords
    weighted_average = [Math]::Round([double]$weightedAverage, 2)
    simple_average = [Math]::Round([double]$simpleAverage, 2)
    median = [Math]::Round([double]$median, 2)
    range = @([Math]::Round([double]$rangeMin, 2), [Math]::Round([double]$rangeMax, 2))
    sample_standard_deviation = [Math]::Round([double]$stdDev, 2)
    chunks = @($rawResults | Sort-Object overall_score -Descending)
}

$summary | ConvertTo-Json -Depth 30 | Set-Content -Encoding UTF8 (Join-Path $OutputDir 'summary.json')
$rawResults | Sort-Object overall_score -Descending | Export-Csv -NoTypeInformation -Encoding UTF8 -LiteralPath (Join-Path $OutputDir 'summary.csv')

$top = @($rawResults | Sort-Object overall_score -Descending | Select-Object -First 10)
$report = New-Object System.Collections.Generic.List[string]
$report.Add('# Diagnóstico SlopTotal del Plan Corto')
$report.Add('')
$report.Add('- Fecha: ' + (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'))
$report.Add('- Fuente: [plan_tesis_cables_pinn.pdf](../plan_tesis_cables_pinn.pdf)')
$report.Add('- API: ' + $Endpoint)
$report.Add('- Chunks enviados: ' + $rawResults.Count)
$report.Add('- Palabras evaluadas: ' + $totalWords)
$report.Add('- Agregación: media ponderada por palabras')
$report.Add('- Límite máximo por llamada: ' + $MaxCharactersPerCall + ' caracteres')
$report.Add('')
$report.Add('## Nivel integrado')
$report.Add('')
$report.Add('- Puntaje ponderado: **' + [Math]::Round([double]$weightedAverage, 2) + '/100**')
$report.Add('- Media simple: ' + [Math]::Round([double]$simpleAverage, 2))
$report.Add('- Mediana: ' + [Math]::Round([double]$median, 2))
$report.Add('- Rango observado: [' + [Math]::Round([double]$rangeMin, 2) + ', ' + [Math]::Round([double]$rangeMax, 2) + ']')
$report.Add('- Desviación estándar muestral: ' + [Math]::Round([double]$stdDev, 2))
$report.Add('')
$report.Add('Los puntajes 45, 55 y 80 son bandas caligradas por SlopTotal para texto humano; no constituyen prueba de autoría. Los textos menores de 80 palabras tienen baja confianza. La desviación estándar es descriptiva y no forma un intervalo inferencial.')
$report.Add('')
$report.Add('## Partes más problemáticas')
$report.Add('')
foreach ($row in $top) {
    $scoreText = if ($null -eq $row.overall_score) { 'sin puntaje' } else { ([double]$row.overall_score).ToString('0.00') }
    $verdictText = if ($row.verdict) { [string]$row.verdict } else { 'sin veredicto' }
    $report.Add(('### {0} - {1}/100 - {2}' -f $row.id, $scoreText, $verdictText))
    $report.Add('')
    $report.Add('- Capítulo: ' + $row.chapter_title)
    $report.Add('- Sección: ' + $row.section)
    $report.Add('- Palabras: ' + $row.words)
    $report.Add('- Extracto: ' + $row.excerpt)
    $report.Add('')
}
$report.Add('## Resultados por chunk')
$report.Add('')
foreach ($row in ($rawResults | Sort-Object overall_score -Descending)) {
    $scoreText = if ($null -eq $row.overall_score) { 'sin puntaje' } else { ([double]$row.overall_score).ToString('0.00') }
    $report.Add(('- {0}: {1}/100 | {2} palabras | {3}' -f $row.id, $scoreText, $row.words, $row.chapter_title))
}

Set-Content -Encoding UTF8 -LiteralPath (Join-Path $OutputDir 'reporte-sloptotal.md') -Value ($report -join "`n")
Write-Host ('Reporte generado: {0}' -f (Join-Path $OutputDir 'reporte-sloptotal.md')) -ForegroundColor Green
