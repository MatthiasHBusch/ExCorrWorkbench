; Inno Setup script of the ExCorr Workbench for Windows: one Setup.exe with Python and every package.
; Do not compile it by hand: installer/build_installer.py stages the files and passes the defines below to ISCC.
;
; Per user, no administrator rights. Layout of the installation:
;   {app}\runtime\              Python with the workbench and its packages (replaced whole by every installation)
;   {app}\excorr-workbench-installation.txt   marker: this folder is an installation of the workbench
;   {app}\excorr.ico            icon of the shortcuts and of the uninstall entry
;   {app}\LICENSE.txt           the workbench's MIT licence
;   {app}\THIRD_PARTY_LICENSES.txt   licences of everything bundled (written at build time)
;   {app}\BUILD_INFO.txt        version, commit and Python of this build
; The shortcuts run  runtime\pythonw.exe -I -m excorr_workbench.launcher  (src/excorr_workbench/launcher.py).
; Data, cache and settings live outside {app} (src/excorr_workbench/config.py); the uninstaller asks about them.
;
; Nothing that is not the installer's own is ever deleted or overwritten: Setup refuses an existing folder that is
; neither empty nor an earlier installation (recognised by the marker and the AppId in it), and the runtime folder is
; deleted (before an installation over an earlier one, and on removal) only where the marker is.

#ifndef AppVersion
  #error Run installer/build_installer.py; it passes AppVersion, VersionNumeric, StageDir, RepoDir and OutputDir.
#endif

#define AppName "ExCorr Workbench"
; fixed for every version: an installation of a new version replaces the old one
#define AppIdPlain "BB115DAB-AC7C-4974-A39E-B3C90BE9C286"
; the mutexes of a running workbench (launcher.MUTEX) and of an MCP server running from the installation
; (launcher.MCP_MUTEX)
#define AppMutexName "ExCorrWorkbench"
#define McpMutexName "ExCorrWorkbenchMCP"
; the marker file (launcher.MARKER), written by build_installer.py with the AppId in it
#define Marker "excorr-workbench-installation.txt"
; the folder name of data, cache and settings (config.APP)
#define DataFolder "ExCorrWorkbench"
; the taskbar groups the start window under the shortcut (launcher.APP_ID)
#define AppUserModel "MatthiasHBusch.ExCorrWorkbench"

[Setup]
AppId={{{#AppIdPlain}}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Matthias Busch
AppPublisherURL=https://github.com/MatthiasHBusch/ExCorrWorkbench
AppSupportURL=https://github.com/MatthiasHBusch/ExCorrWorkbench/issues
AppUpdatesURL=https://github.com/MatthiasHBusch/ExCorrWorkbench/releases
VersionInfoVersion={#VersionNumeric}
VersionInfoProductVersion={#VersionNumeric}
VersionInfoProductTextVersion={#AppVersion}
VersionInfoDescription={#AppName} Setup
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\{#AppName}
DirExistsWarning=no
DisableProgramGroupPage=yes
AllowNoIcons=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
AppMutex={#AppMutexName},{#McpMutexName}
LicenseFile={#StageDir}\..\LICENSE_PAGE.txt
SetupIconFile={#RepoDir}\src\excorr_workbench\web\excorr.ico
UninstallDisplayIcon={app}\excorr.ico
UninstallDisplayName={#AppName}
WizardStyle=modern
ShowLanguageDialog=auto
OutputDir={#OutputDir}
OutputBaseFilename=ExCorrWorkbench-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "german"; MessagesFile: "compiler:Languages\German.isl"

[Messages]
english.SetupAppRunningError=Setup has detected that %1 is running: the workbench in the browser, or its agent link that Claude Desktop uses.%n%nPlease quit the workbench (link 'quit' at the bottom of its pages) and quit Claude Desktop (also in the notification area). Then click OK to continue, or Cancel to exit.
english.UninstallAppRunningError=Uninstall has detected that %1 is running: the workbench in the browser, or its agent link that Claude Desktop uses.%n%nPlease quit the workbench (link 'quit' at the bottom of its pages) and quit Claude Desktop (also in the notification area). Then click OK to continue, or Cancel to exit.
german.SetupAppRunningError=Das Setup hat festgestellt, dass %1 läuft: die Workbench im Browser oder ihre Agenten-Anbindung, die Claude Desktop verwendet.%n%nBitte beenden Sie die Workbench (Link 'quit' unten auf ihren Seiten) und beenden Sie Claude Desktop (auch im Infobereich der Taskleiste). Klicken Sie dann auf "OK", um fortzufahren, oder auf "Abbrechen", um das Setup zu beenden.
german.UninstallAppRunningError=Die Deinstallation hat festgestellt, dass %1 läuft: die Workbench im Browser oder ihre Agenten-Anbindung, die Claude Desktop verwendet.%n%nBitte beenden Sie die Workbench (Link 'quit' unten auf ihren Seiten) und beenden Sie Claude Desktop (auch im Infobereich der Taskleiste). Klicken Sie dann auf "OK", um fortzufahren, oder auf "Abbrechen", um die Deinstallation zu beenden.

[CustomMessages]
english.ForeignFolder=The folder%n%n%1%n%nalready holds other files and is not an installation of ExCorr Workbench, or it is a link to another place. Setup does not install into it, so that nothing in it is overwritten or deleted.%n%nChoose a new or empty folder. (An earlier installation of the workbench is replaced; files you put next to the program stay, but everything inside its folder "runtime" belongs to the program.)
german.ForeignFolder=Der Ordner%n%n%1%n%nenthält bereits andere Dateien und ist keine Installation der ExCorr Workbench, oder er ist eine Verknüpfung zu einem anderen Ort. Das Setup installiert nicht dorthin, damit darin nichts überschrieben oder gelöscht wird.%n%nWählen Sie einen neuen oder leeren Ordner. (Eine frühere Installation der Workbench wird ersetzt; Dateien, die Sie neben das Programm legen, bleiben erhalten, aber alles im Ordner "runtime" gehört zum Programm.)
english.DeleteUserData=Also delete the downloaded ExCorr 2.0 data, the results the workbench computed (cache) and its settings?%n%n%1%n%2%n%3%n%nThese default folders are shared with a pip installation of the workbench by the same user. Folders moved with the EXCORR_WORKBENCH_* environment variables, and files you chose elsewhere, are not touched.%n%nChoose No to keep them, for example for a later installation.
german.DeleteUserData=Auch die heruntergeladenen Daten von ExCorr 2.0, die von der Workbench berechneten Ergebnisse (Cache) und ihre Einstellungen löschen?%n%n%1%n%2%n%3%n%nDiese Standardordner nutzt auch eine pip-Installation der Workbench desselben Benutzers. Ordner, die mit den Umgebungsvariablen EXCORR_WORKBENCH_* verlegt wurden, und Dateien, die Sie an anderer Stelle gewählt haben, bleiben unberührt.%n%nWählen Sie "Nein", um sie zu behalten, etwa für eine spätere Installation.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; an installation over an earlier one: no file of the old Python tree stays behind (only in our own folder)
Type: filesandordirs; Name: "{app}\runtime"; Check: OwnRuntime(ExpandConstant('{app}'))

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-I -m excorr_workbench.launcher"; WorkingDir: "{app}"; IconFilename: "{app}\excorr.ico"; Comment: "Explore ExCorr 2.0 in the browser"; AppUserModelID: "{#AppUserModel}"; Check: not WizardNoIcons
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-I -m excorr_workbench.launcher"; WorkingDir: "{app}"; IconFilename: "{app}\excorr.ico"; Comment: "Explore ExCorr 2.0 in the browser"; AppUserModelID: "{#AppUserModel}"; Tasks: desktopicon

[Run]
Filename: "{app}\runtime\pythonw.exe"; Parameters: "-I -m excorr_workbench.launcher"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: postinstall nowait skipifsilent

[Code]
{ Is the path a junction, a symbolic link or another reparse point (or cannot be inspected)? }
function ReparsePoint(Dir: String): Boolean;
var
  F: TFindRec;
begin
  Result := False;
  Dir := RemoveBackslashUnlessRoot(Dir);
  if not (DirExists(Dir) or FileExists(Dir)) then
    exit;
  if FindFirst(Dir, F) then
  try
    Result := (F.Attributes and $400) <> 0;           { FILE_ATTRIBUTE_REPARSE_POINT }
  finally
    FindClose(F);
  end
  else
    Result := True;                                   { cannot be inspected: treat as foreign }
end;

{ Is Dir an installation of this application (not a link to somewhere else)? Its marker file names the AppId. }
function OwnInstallation(Dir: String): Boolean;
var
  Text: AnsiString;
begin
  Result := (not ReparsePoint(Dir)) and LoadStringFromFile(AddBackslash(Dir) + '{#Marker}', Text) and
            (Pos('{#AppIdPlain}', String(Text)) > 0);
end;

{ The runtime folder may be deleted: it lies in our own installation and is a real folder, not a link. }
function OwnRuntime(Dir: String): Boolean;
begin
  Result := OwnInstallation(Dir) and not ReparsePoint(AddBackslash(Dir) + 'runtime');
end;

{ Something at that path that holds anything at all, or that cannot be listed: fails closed. A path that does not
  exist is empty; a file at that path is not. }
function NotEmpty(Dir: String): Boolean;
var
  F: TFindRec;
begin
  Result := True;
  if FileExists(Dir) and not DirExists(Dir) then
    exit;                                             { a file, not a folder }
  if not DirExists(Dir) then
  begin
    Result := False;
    exit;
  end;
  if not FindFirst(AddBackslash(Dir) + '*', F) then
    exit;                                             { cannot be listed: not empty }
  try
    Result := False;
    repeat
      if (F.Name <> '.') and (F.Name <> '..') then
      begin
        Result := True;
        exit;
      end;
    until not FindNext(F);
  finally
    FindClose(F);
  end;
end;

{ Refused: a junction or other reparse point (it points somewhere else), and anything not empty that is not an
  earlier installation. }
function ForeignFolder(Dir: String): Boolean;
begin
  Result := ReparsePoint(Dir) or (NotEmpty(Dir) and not OwnInstallation(Dir));
end;

{ Interactive: refuse the folder on the folder page already (silent: PrepareToInstall below refuses it). }
function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpSelectDir) and not WizardSilent and ForeignFolder(WizardDirValue) then
  begin
    MsgBox(FmtMessage(CustomMessage('ForeignFolder'), [WizardDirValue]), mbError, MB_OK);
    Result := False;
  end;
end;

{ Interactive and silent (/DIR=...): the last check before anything is written; Setup ends with exit code 7. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if ForeignFolder(ExpandConstant('{app}')) then
    Result := FmtMessage(CustomMessage('ForeignFolder'), [ExpandConstant('{app}')]);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data, Cache, Settings: String;
begin
  { files the runtime wrote after the installation (compiled modules, numba's cache): only in our own folder }
  if (CurUninstallStep = usUninstall) and OwnRuntime(ExpandConstant('{app}')) then
    DelTree(ExpandConstant('{app}\runtime'), True, True, True);
  if (CurUninstallStep <> usPostUninstall) or UninstallSilent then
    exit;                                  { a silent uninstall keeps data, cache and settings }
  Data := ExpandConstant('{localappdata}\{#DataFolder}\data');
  Cache := ExpandConstant('{localappdata}\{#DataFolder}\cache');
  Settings := ExpandConstant('{userappdata}\{#DataFolder}');
  if not (DirExists(Data) or DirExists(Cache) or DirExists(Settings)) then
    exit;
  if MsgBox(FmtMessage(CustomMessage('DeleteUserData'), [Data, Cache, Settings]), mbConfirmation,
            MB_YESNO or MB_DEFBUTTON2) = IDYES then
  begin
    DelTree(Data, True, True, True);
    DelTree(Cache, True, True, True);
    DelTree(Settings, True, True, True);
    RemoveDir(ExpandConstant('{localappdata}\{#DataFolder}'));   { only when nothing else is in it }
  end;
end;
