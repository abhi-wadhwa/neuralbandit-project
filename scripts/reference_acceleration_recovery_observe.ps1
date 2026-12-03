param([Parameter(Mandatory=$true)][string]$OutputPath)

if (Test-Path -LiteralPath $OutputPath) { throw 'Preserve existing resource receipts' }
$counterSets = Get-Counter -Counter '\Memory\Available Bytes','\Memory\Committed Bytes','\Memory\Commit Limit','\Processor(_Total)\% Processor Time' -SampleInterval 5 -MaxSamples 12
$observations = @($counterSets | ForEach-Object {
    $values = @{}
    foreach ($sample in $_.CounterSamples) { $values[$sample.Path.Substring($sample.Path.LastIndexOf('\') + 1)] = $sample.CookedValue }
    @{
        at_utc = $_.Timestamp.ToUniversalTime().ToString('o')
        available_physical_bytes = [long]$values['Available Bytes']
        committed_bytes = [long]$values['Committed Bytes']
        commit_limit_bytes = [long]$values['Commit Limit']
        commit_headroom_bytes = [long]($values['Commit Limit'] - $values['Committed Bytes'])
        system_cpu_percent = $values['% Processor Time']
    }
})
$receipt = @{
    kind = 'direct_windows_resource_observation_after_reference_hold'
    coordinator = 24932
    coordinator_stopped = $true
    observations = $observations
    minimum_available_gib = ($observations.available_physical_bytes | Measure-Object -Minimum).Minimum / 1GB
    minimum_commit_headroom_gib = ($observations.commit_headroom_bytes | Measure-Object -Minimum).Minimum / 1GB
    mean_cpu_percent = ($observations.system_cpu_percent | Measure-Object -Average).Average
}
$encoded = $receipt | ConvertTo-Json -Depth 6
[System.IO.File]::WriteAllText([System.IO.Path]::GetFullPath($OutputPath), $encoded + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
[pscustomobject]$receipt | Select-Object coordinator,minimum_available_gib,minimum_commit_headroom_gib,mean_cpu_percent | ConvertTo-Json
