"""Read owned Windows process working sets and WDDM dedicated-allocation counters.

Counters describe allocations, not independently proven physical residency.
No unrelated process IDs, names, command lines or paths enter the result.
"""
import json
import os
import subprocess


def qualify(raw, owned):
    """Do not attribute a reused PID's memory to a departed owned process."""
    rows = {int(row['pid']): row for row in raw.get('processes', [])}
    counters = {int(row['pid']): row for row in raw.get('gpu', [])}
    result = {'gpu_counter_available': raw.get('gpu_counter_available', False),
              'gpu_counter_error_class': raw.get('gpu_counter_error_class'),
              'processes': []}
    for pid, created in sorted(owned.items()):
        row = rows.get(pid)
        match = row is not None and str(row['created']) == created
        counter = counters.get(pid)
        result['processes'].append({
            'pid': pid, 'expected_creation': created,
            'pid_present': row is not None, 'owned_identity_present': match,
            'working_set_bytes': row.get('working_set_bytes') if match else None,
            'dedicated_counter_bytes': counter['bytes'] if match and counter else None,
            'dedicated_counter_samples': counter['samples'] if match and counter else 0,
        })
    return result


def owned_memory(owned):
    if os.name != 'nt':
        return {'available': False, 'reason': 'Windows telemetry only'}
    if not owned or any(type(pid) is not int or pid <= 0 for pid in owned):
        raise ValueError('positive owned process IDs required')
    ids = ','.join(str(pid) for pid in sorted(owned))
    script = r'''
$ErrorActionPreference='Stop'
$wanted=@(IDS)
$rows=@(Get-CimInstance Win32_Process | Where-Object { $wanted -contains [int]$_.ProcessId } |
    ForEach-Object { @{pid=[int]$_.ProcessId;created=$_.CreationDate;working_set_bytes=[long]$_.WorkingSetSize} })
$gpu=@();$counterAvailable=$false;$errorClass=$null
try {
    $samples=(Get-Counter '\GPU Process Memory(*)\Dedicated Usage').CounterSamples
    $totals=@{};$counts=@{}
    foreach ($s in $samples) {
        if ($s.InstanceName -match '^pid_(\d+)_' -and $wanted -contains [int]$Matches[1] -and $s.Status -in 0,1) {
            $id=[int]$Matches[1]
            $totals[$id]+=[long]$s.CookedValue;$counts[$id]+=1
        }
    }
    foreach ($id in $totals.Keys) { $gpu+=@{pid=$id;bytes=$totals[$id];samples=$counts[$id]} }
    $counterAvailable=$true
} catch { $errorClass=$_.Exception.GetType().Name }
@{processes=$rows;gpu=$gpu;gpu_counter_available=$counterAvailable;gpu_counter_error_class=$errorClass} |
    ConvertTo-Json -Depth 5 -Compress
'''.replace('IDS', ids)
    try:
        completed = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive',
                                    '-Command', script], capture_output=True,
                                   text=True, timeout=20, check=True)
        result = qualify(json.loads(completed.stdout), owned)
        result['available'] = True
        return result
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        return {'available': False, 'error_class': type(exc).__name__}
