; Decode Vision Windows Installer Script (Inno Setup 6)
; Publisher: Decode Labs

#ifndef Edition
  #define Edition "CUDA"
#endif
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef DesktopDistDir
  #define DesktopDistDir "..\desktop\dist\win-unpacked"
#endif

[Setup]
AppId={{8D4F6138-6A0E-4988-902A-B73E0E23D1A0}
AppName=Decode Vision
AppVersion={#AppVersion}
AppVerName=Decode Vision v{#AppVersion} ({#Edition} Edition)
AppPublisher=Decode Labs
AppPublisherURL=https://github.com/NirajPawar2004/Vision_Decode
AppSupportURL=https://github.com/NirajPawar2004/Vision_Decode
AppUpdatesURL=https://github.com/NirajPawar2004/Vision_Decode/releases
DefaultDirName={localappdata}\Programs\DecodeLabs\DecodeVision
DefaultGroupName=Decode Vision
AllowNoIcons=yes
LicenseFile=..\LICENSE
OutputDir=output
OutputBaseFilename=DecodeVision-Setup-v{#AppVersion}-{#Edition}-x64
SetupIconFile=assets\decode_vision.ico
UninstallDisplayIcon={app}\Decode Vision.exe
Compression=lzma2/fast
SolidCompression=no
#if Edition == "CUDA"
DiskSpanning=yes
DiskSliceSize=1900000000
#endif
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
DisableProgramGroupPage=yes
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "autostartengine"; Description: "Start Decode Vision Local AI Engine automatically when signing in"; GroupDescription: "Local Engine Integration:"; Flags: unchecked

[Files]
Source: "{#DesktopDistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Decode Vision"; Filename: "{app}\Decode Vision.exe"; IconFilename: "{app}\resources\icon.ico"
Name: "{group}\Decode Vision Local AI Engine"; Filename: "{app}\resources\backend\DecodeVisionEngine.exe"; IconFilename: "{app}\resources\icon.ico"
Name: "{group}\Uninstall Decode Vision"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Decode Vision"; Filename: "{app}\Decode Vision.exe"; IconFilename: "{app}\resources\icon.ico"; Tasks: desktopicon

[Registry]
; Register decodevision:// custom protocol so website "Open Local Application" launches desktop app
Root: HKCU; Subkey: "Software\Classes\decodevision"; ValueType: string; ValueName: ""; ValueData: "URL:Decode Vision Protocol"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\decodevision"; ValueType: string; ValueName: "URL Protocol"; ValueData: ""
Root: HKCU; Subkey: "Software\Classes\decodevision\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\Decode Vision.exe,0"
Root: HKCU; Subkey: "Software\Classes\decodevision\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\Decode Vision.exe"" ""%1"""

; Optional background local engine launch on user sign-in for web-bridge convenience
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "DecodeVisionLocalEngine"; ValueData: """{app}\resources\backend\DecodeVisionEngine.exe"""; Flags: uninsdeletevalue; Tasks: autostartengine

[Run]
Filename: "{app}\Decode Vision.exe"; Description: "{cm:LaunchProgram,Decode Vision}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
