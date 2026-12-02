#include "AEConfig.h"
#include "AE_EffectVers.h"

#ifndef AE_OS_WIN
	#include "AE_General.r"
#endif

resource 'PiPL' (16000) {
	{
		Kind { AEEffect },
		Name { "OneEighty Motion Blur" },
		Category { "OneEighty" },
#ifdef AE_OS_WIN
	#if defined(AE_PROC_INTELx64)
		CodeWin64X86 {"EffectMain"},
	#elif defined(AE_PROC_ARM64)
		CodeWinARM64 {"EffectMain"},
	#endif
#elif defined(AE_OS_MAC)
		/* Apple Silicon only: the bundle has no x86_64 slice */
		CodeMacARM64 {"EffectMain"},
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		/* PF_VERSION(0,12,1,DEVELOP,1) = (12<<15)|(1<<11)|1 */
		AE_Effect_Version { 395265 },
		AE_Effect_Info_Flags { 0 },
		/* PF_OutFlag_WIDE_TIME_INPUT | PF_OutFlag_SEND_UPDATE_PARAMS_UI */
		AE_Effect_Global_OutFlags { 0x04000002 },
		/* PF_OutFlag2_SUPPORTS_THREADED_RENDERING */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },
		AE_Effect_Match_Name { "OneEighty MotionBlur" },
		AE_Reserved_Info { 0 },
		AE_Effect_Support_URL { "https://github.com/thinkvp/OneEighty" }
	}
};
