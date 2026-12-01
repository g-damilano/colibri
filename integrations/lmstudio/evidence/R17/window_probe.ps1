param(
    [ValidateSet('capture','click','keys')][string]$Action='capture',
    [int]$X=0,
    [int]$Y=0,
    [string]$Output,
    [string]$Keys
)
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public class LMSProbe {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left,Top,Right,Bottom; }
    [StructLayout(LayoutKind.Sequential)] public struct POINT { public int X,Y; }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h,out RECT r);
    [DllImport("user32.dll")] public static extern bool ClientToScreen(IntPtr h,ref POINT p);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h,IntPtr dc,uint f);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr h,uint m,IntPtr w,IntPtr l);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h,int c);
}
'@
$p=Get-Process 'LM Studio' | Where-Object { $_.MainWindowHandle -ne 0 } | Select-Object -First 1
if (-not $p) { throw 'LM Studio window not found' }
$h=$p.MainWindowHandle
if ([LMSProbe]::IsIconic($h)) { [void][LMSProbe]::ShowWindow($h,9) }
$r=New-Object LMSProbe+RECT
[void][LMSProbe]::GetWindowRect($h,[ref]$r)
if ($Action -eq 'click') {
    if ($X -lt 0 -or $Y -lt 0 -or $X -ge ($r.Right-$r.Left) -or $Y -ge ($r.Bottom-$r.Top)) { throw 'Click outside window' }
    $origin=New-Object LMSProbe+POINT
    [void][LMSProbe]::ClientToScreen($h,[ref]$origin)
    $cx=$X+$r.Left-$origin.X; $cy=$Y+$r.Top-$origin.Y
    $lp=[IntPtr](($cy -shl 16) -bor ($cx -band 65535))
    [void][LMSProbe]::PostMessage($h,0x0200,[IntPtr]::Zero,$lp)
    [void][LMSProbe]::PostMessage($h,0x0201,[IntPtr]1,$lp)
    [void][LMSProbe]::PostMessage($h,0x0202,[IntPtr]::Zero,$lp)
    Write-Output 'Window-scoped click posted; inspect a fresh capture.'
} elseif ($Action -eq 'keys') {
    if (-not [LMSProbe]::SetForegroundWindow($h)) { throw 'Cannot focus LM Studio; no keys sent' }
    [System.Windows.Forms.SendKeys]::SendWait($Keys)
    Write-Output 'Keys sent to focused LM Studio; inspect a fresh capture.'
} else {
    if (-not $Output) { throw 'Private output path required' }
    if (Test-Path $Output) { throw 'Do not overwrite an earlier capture' }
    $bmp=New-Object System.Drawing.Bitmap ($r.Right-$r.Left),($r.Bottom-$r.Top)
    $g=[System.Drawing.Graphics]::FromImage($bmp);$dc=$g.GetHdc()
    try {
        if (-not [LMSProbe]::PrintWindow($h,$dc,2)) { throw 'Window capture failed' }
    } finally { $g.ReleaseHdc($dc) }
    try { $bmp.Save($Output) } finally { $g.Dispose();$bmp.Dispose() }
    Write-Output 'Private LM Studio window capture saved.'
}
