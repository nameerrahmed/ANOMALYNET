param([string]$SessionId)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$baseUrl = 'http://127.0.0.1:8000'
$tray = New-Object System.Windows.Forms.NotifyIcon
$tray.Icon = [System.Drawing.SystemIcons]::Information
$tray.Text = 'ANOMALYNET monitoring'
$tray.ContextMenuStrip = New-Object System.Windows.Forms.ContextMenuStrip
$openDashboard = { Start-Process "$baseUrl/app#monitor-tab" }
$tray.add_DoubleClick($openDashboard)
[void]$tray.ContextMenuStrip.Items.Add('Open live dashboard', $null, $openDashboard)
[void]$tray.ContextMenuStrip.Items.Add('Stop monitoring', $null, {
    try { Invoke-RestMethod -Method Post -Uri "$baseUrl/api/monitor/$SessionId/stop" -TimeoutSec 90 | Out-Null }
    finally { [System.Windows.Forms.Application]::ExitThread() }
})
$script:lastAlert = 0
$script:lastNotice = [datetime]::MinValue
$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 4000
$timer.add_Tick({
    try {
        $state = Invoke-RestMethod "$baseUrl/api/monitor/status" -TimeoutSec 2
        if ($state.id -ne $SessionId -or $state.state -ne 'running') {
            [System.Windows.Forms.Application]::ExitThread()
        } elseif ($state.review -gt $script:lastAlert -and ([datetime]::Now - $script:lastNotice).TotalSeconds -ge 60) {
            $count = $state.review - $script:lastAlert
            $tray.ShowBalloonTip(5000,'ANOMALYNET',"$count new flows need review. Open the live dashboard.",[System.Windows.Forms.ToolTipIcon]::Info)
            $script:lastAlert = $state.review
            $script:lastNotice = [datetime]::Now
        }
    } catch { [System.Windows.Forms.Application]::ExitThread() }
})
$tray.add_BalloonTipClicked($openDashboard)
try {
    $tray.Visible = $true
    $timer.Start()
    [System.Windows.Forms.Application]::Run()
} finally { $timer.Dispose(); $tray.Dispose() }
