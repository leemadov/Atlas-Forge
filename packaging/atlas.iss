[Setup]
AppId=AtlasAI.AtlasForge
AppName=Atlas Forge
AppVersion=0.4.0
AppPublisher=Atlas AI
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DefaultDirName={localappdata}\Programs\Atlas Forge
PrivilegesRequired=lowest
SetupIconFile=atlas.ico
UninstallDisplayIcon={app}\Atlas Forge.exe
OutputBaseFilename=Atlas-Forge-0.4.0-Setup
OutputDir=..\dist
Compression=lzma2
SolidCompression=yes
CloseApplications=yes
[Files]
Source: "..\dist\Atlas Forge\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
[Icons]
Name: "{userprograms}\Atlas Forge"; Filename: "{app}\Atlas Forge.exe"
