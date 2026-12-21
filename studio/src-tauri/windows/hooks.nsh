; Unsloth NSIS installer hooks

!macro NSIS_HOOK_PREINSTALL
  ; The updater runs this per-user installer unelevated, so an install under Program Files
  ; failed at the first File (#15866): relaunch elevated once; a declined prompt falls through.
  ${If} $UpdateMode = 1
    Push $0
    Push $1
    System::Call 'shell32::IsUserAnAdmin() i .r0'
    ClearErrors
    ${GetOptions} $CMDLINE "/UNSLOTHRELAUNCH" $1
    ${If} ${Errors}
    ${AndIf} $0 = 0
      ClearErrors
      FileOpen $1 "$INSTDIR\.unsloth-update-write-probe" w
      ${If} ${Errors}
        ${GetParameters} $1
        ClearErrors
        ExecShell "runas" "$EXEPATH" "/UNSLOTHRELAUNCH $1 /D=$INSTDIR"
        ${IfNot} ${Errors}
          Quit
        ${EndIf}
      ${Else}
        FileClose $1
        Delete "$INSTDIR\.unsloth-update-write-probe"
      ${EndIf}
    ${EndIf}
    Pop $1
    Pop $0
  ${EndIf}

  ; Windows bundles carry only install.ps1 now. NSIS writes the current resource manifest
  ; and deletes nothing, so an in-place upgrade from a release that shipped both would keep
  ; install.sh forever and make the non-recursive RMDir "$INSTDIR" fail at uninstall.
  ; Gated on our own executable being there: this hook runs before the user can still cancel,
  ; and the directory can be one they picked themselves, so only a directory that already
  ; holds an Unsloth install is ours to tidy.
  ${If} ${FileExists} "$INSTDIR\${MAINBINARYNAME}.exe"
    Delete "$INSTDIR\install.sh"
  ${EndIf}
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  ; Same file, for anyone uninstalling a version that never ran the hook above.
  ${If} ${FileExists} "$INSTDIR\${MAINBINARYNAME}.exe"
    Delete "$INSTDIR\install.sh"
  ${EndIf}
!macroend

; The HF cache is shared with other tools: deleted only when the confirm-page box is ticked.
Var UnslothHome
Var UnslothHfHub
Var UnslothHfXet
Var UnslothHfFailed
Var DeleteHfCacheCheckbox
Var DeleteHfCacheCheckboxState

; Resolved as huggingface_hub does. An explicit HF_XET_CACHE is left empty: a user-chosen folder.
!macro UNSLOTH_RESOLVE_HF_CACHE
  Push $0
  ; Python's "~" is USERPROFILE, which can differ from the known-folder $PROFILE.
  ReadEnvStr $UnslothHome USERPROFILE
  ${If} $UnslothHome == ""
    StrCpy $UnslothHome $PROFILE
  ${EndIf}
  ${WordReplace} $UnslothHome "/" "\" "+" $UnslothHome
  !insertmacro UNSLOTH_NORMALIZE_PATH $UnslothHome
  ReadEnvStr $0 HF_HOME
  ${If} $0 == ""
    ReadEnvStr $0 XDG_CACHE_HOME
    ${If} $0 == ""
      StrCpy $0 "$UnslothHome\.cache"
    ${EndIf}
    ; Every base is checked before a suffix is appended: "D:" + "\x" would be the D:\ root.
    !insertmacro UNSLOTH_NORMALIZE_PATH $0
    StrCpy $0 "$0\huggingface"
  ${EndIf}
  !insertmacro UNSLOTH_NORMALIZE_PATH $0
  ReadEnvStr $UnslothHfHub HF_HUB_CACHE
  ${If} $UnslothHfHub == ""
    ReadEnvStr $UnslothHfHub HUGGINGFACE_HUB_CACHE
  ${EndIf}
  ${If} $UnslothHfHub == ""
    StrCpy $UnslothHfHub "$0\hub"
  ${EndIf}
  ReadEnvStr $UnslothHfXet HF_XET_CACHE
  ${If} $UnslothHfXet == ""
    StrCpy $UnslothHfXet "$0\xet"
  ${Else}
    StrCpy $UnslothHfXet ""
  ${EndIf}
  !insertmacro UNSLOTH_NORMALIZE_PATH $UnslothHfHub
  !insertmacro UNSLOTH_NORMALIZE_PATH $UnslothHfXet
  Pop $0
!macroend

; Mirrors huggingface_hub's expandvars(expanduser(path)): "~" first, then variables. Paths
; ExpandEnvStrings would read differently from ntpath.expandvars are cleared: "$NAME", "%" after
; a quote (ntpath keeps quoted text literal) and "%" left after expansion ("%%"). So are relative
; paths. NSIS drops "/" from paths (C:\Data/Cache acts on C:\DataCache), so it is converted.
!macro UNSLOTH_NORMALIZE_PATH _P
  Push $1
  StrCpy $1 ${_P} 2
  ${If} ${_P} == "~"
  ${OrIf} $1 == "~\"
  ${OrIf} $1 == "~/"
    StrCpy $1 ${_P} "" 1
    StrCpy ${_P} "$UnslothHome$1"
  ${EndIf}
  ${WordReplace} ${_P} "$$" "" "+" $1
  ${If} $1 != ${_P}
    StrCpy ${_P} ""
  ${EndIf}
  ${WordReplace} ${_P} "%" "" "+" $1
  ${If} $1 != ${_P}
    ${WordReplace} ${_P} "'" "" "+" $1
    ${If} $1 != ${_P}
      StrCpy ${_P} ""
    ${EndIf}
  ${EndIf}
  ExpandEnvStrings ${_P} ${_P}
  ${WordReplace} ${_P} "%" "" "+" $1
  ${If} $1 != ${_P}
    StrCpy ${_P} ""
  ${EndIf}
  ${WordReplace} ${_P} "/" "\" "+" ${_P}
  StrCpy $1 ${_P} 2 1
  ${If} $1 != ":\"
    StrCpy $1 ${_P} 2
    ${If} $1 != "\\"
      StrCpy ${_P} ""
    ${EndIf}
  ${EndIf}
  Pop $1
!macroend

; RMDir /r follows junctions and would empty their targets; this unlinks a link instead.
Function un.UnslothRemoveTree
  Exch $0
  Push $1
  Push $2
  Push $3
  ${GetFileAttributes} $0 "REPARSE_POINT" $3
  ${If} $3 = 1
    RMDir $0
    Delete $0
  ${ElseIf} ${FileExists} "$0\*"
    FindFirst $1 $2 "$0\*"
    ${DoWhile} $2 != ""
      ${If} $2 != "."
      ${AndIf} $2 != ".."
        Push "$0\$2"
        Call un.UnslothRemoveTree
      ${EndIf}
      FindNext $1 $2
    ${Loop}
    FindClose $1
    RMDir $0
  ${Else}
    Delete $0
  ${EndIf}
  Pop $3
  Pop $2
  Pop $1
  Pop $0
FunctionEnd

!macro UNSLOTH_RMDIR_TRACKED Path
  Push "${Path}"
  Call un.UnslothRemoveTree
  ${If} ${FileExists} "${Path}"
    StrCpy $UnslothHfFailed 1
    DetailPrint "Could not remove: ${Path}"
  ${Else}
    DetailPrint "Removed: ${Path}"
  ${EndIf}
!macroend

; Only cache entries go, never the hub wholesale: HF_HUB_CACHE may name a folder holding more.
!macro UNSLOTH_DELETE_HF_CACHE
  Push $0
  Push $1
  Push $2
  Push $3
  Push $4
  ; 2 until the hub is opened, so an unreachable cache is not reported as removed.
  StrCpy $UnslothHfFailed 2
  ${If} $UnslothHfHub != ""
  ${AndIf} ${FileExists} "$UnslothHfHub\*"
    StrCpy $UnslothHfFailed 0
    FindFirst $0 $1 "$UnslothHfHub\*"
    ${DoWhile} $1 != ""
      StrCpy $2 $1 8
      StrCpy $3 $1 10
      StrCpy $4 $1 9
      ${If} $1 == ".locks"
      ${OrIf} $2 == "models--"
      ${OrIf} $2 == "spaces--"
      ${OrIf} $3 == "datasets--"
      ${OrIf} $4 == "kernels--"
        ; A matching file is not ours.
        ${If} ${FileExists} "$UnslothHfHub\$1\*"
          !insertmacro UNSLOTH_RMDIR_TRACKED "$UnslothHfHub\$1"
        ${EndIf}
      ; huggingface_hub 1.32+ keeps Xet weights in a cache-wide store; its marker proves the folder is that store.
      ${ElseIf} $1 == "blobs"
      ${AndIf} ${FileExists} "$UnslothHfHub\blobs\.huggingface-shared-blobs"
        !insertmacro UNSLOTH_RMDIR_TRACKED "$UnslothHfHub\$1"
      ${EndIf}
      ClearErrors
      FindNext $0 $1
    ${Loop}
    FindClose $0
    ; Never unlink a hub that is itself a junction: RMDir removes a link even when its target is not empty.
    ${GetFileAttributes} $UnslothHfHub "REPARSE_POINT" $2
    ${If} $2 <> 1
      RMDir "$UnslothHfHub"
    ${EndIf}
  ${EndIf}
  ${If} $UnslothHfXet != ""
  ${AndIf} ${FileExists} "$UnslothHfXet\*"
    !insertmacro UNSLOTH_RMDIR_TRACKED "$UnslothHfXet"
  ${EndIf}
  ${If} $UnslothHfFailed = 1
    DetailPrint "Some downloaded models could not be removed from $UnslothHfHub"
  ${ElseIf} $UnslothHfFailed = 2
    DetailPrint "No Hugging Face cache found at $UnslothHfHub; nothing removed there."
  ${Else}
    DetailPrint "Removed downloaded models from $UnslothHfHub"
  ${EndIf}
  Pop $4
  Pop $3
  Pop $2
  Pop $1
  Pop $0
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ; Desktop uninstall must not remove $PROFILE\.unsloth. The CLI/web
  ; installers also use that tree for environments, models, outputs, and
  ; configuration, and there has been no prior public desktop release whose
  ; private state needs cleanup here.
  DetailPrint "Preserved shared Unsloth data at $PROFILE\.unsloth"
  ; An update runs this uninstaller too; it must never touch models.
  ${If} $UpdateMode <> 1
    !insertmacro UNSLOTH_RESOLVE_HF_CACHE
    ${If} $DeleteHfCacheCheckboxState = 1
      !insertmacro UNSLOTH_DELETE_HF_CACHE
    ${ElseIf} $UnslothHfHub != ""
      DetailPrint "Kept downloaded models (Hugging Face cache) at $UnslothHfHub"
    ${Else}
      DetailPrint "Kept downloaded models (Hugging Face cache)."
    ${EndIf}
    DetailPrint "A custom Models folder chosen in Unsloth Studio Settings is never removed."
  ${EndIf}
!macroend
