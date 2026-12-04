Set fs = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
folder = fs.GetParentFolderName(WScript.ScriptFullName)
project = fs.GetParentFolderName(fs.GetParentFolderName(folder))
python = project & "\.env-act\Scripts\pythonw.exe"
If Not fs.FileExists(python) Then
    MsgBox "SO-101 Python environment is missing (.env-act).", 16, "SO-101"
    WScript.Quit 1
End If
shell.CurrentDirectory = project
shell.Run Chr(34) & python & Chr(34) & " " & Chr(34) & folder & "\train_smolvla.py" & Chr(34), 0, False
