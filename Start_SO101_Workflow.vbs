Set fs = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fs.GetParentFolderName(WScript.ScriptFullName)
python = root & "\.env-act\Scripts\pythonw.exe"
If Not fs.FileExists(python) Then
    MsgBox "SO-101 Python environment is missing (.env-act).", 16, "SO-101"
    WScript.Quit 1
End If
shell.CurrentDirectory = root
shell.Run Chr(34) & python & Chr(34) & " -m act_demo.odsc.hardware.workflow_ui", 0, False
