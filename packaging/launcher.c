#define UNICODE
#define _UNICODE
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

// Start only the interpreter packaged next to this executable.
static WCHAR home[32768], interpreter[32768], command[32768];
static STARTUPINFOW startup;
static PROCESS_INFORMATION child;
int WINAPI WinMain(HINSTANCE current, HINSTANCE previous, LPSTR args, int show) {
    DWORD length = GetModuleFileNameW(NULL, home, 32768);
    if (!length || length > 32600) goto fail;
    while (length && home[length-1] != L'\\') length--;
    if (!length) goto fail;
    home[length] = 0;
    lstrcpyW(interpreter, home);
    lstrcatW(interpreter, L"runtime\\pythonw.exe");
    lstrcpyW(command, L"\"");
    lstrcatW(command, interpreter);
    lstrcatW(command, L"\" -B -X utf8 app\\start.py");
    startup.cb = sizeof(startup);
    if (!CreateProcessW(interpreter,command,NULL,NULL,FALSE,0,NULL,home,&startup,&child)) goto fail;
    CloseHandle(child.hThread);
    WaitForSingleObject(child.hProcess,INFINITE);
    DWORD code=1;
    GetExitCodeProcess(child.hProcess,&code);
    CloseHandle(child.hProcess);
    if (code) MessageBoxW(NULL,L"Atlas Forge stopped unexpectedly. Run diagnostics.bat from the extracted folder for details.",L"Atlas Forge",MB_ICONERROR);
    ExitProcess(code);
fail:
    MessageBoxW(NULL,L"Extract the complete ZIP before launching. Keep the app and runtime folders beside Atlas Forge.exe.",L"Atlas Forge",MB_ICONERROR);
    ExitProcess(1);
}
