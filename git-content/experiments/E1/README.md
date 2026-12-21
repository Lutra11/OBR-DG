# E1: Protocol A — ICAFusion Source Only

正式源域基线：LLVIP 训练，CVC-14 / Aligned-FLIR 测试。

固定设置：seed 100、100 epochs、640×640、batch size 4、source validation 选模、target 仅测试。

运行：

```powershell
Set-Location -LiteralPath 'E:\OBR-DG\git-content\experiments\E1'
.\run.ps1
```

