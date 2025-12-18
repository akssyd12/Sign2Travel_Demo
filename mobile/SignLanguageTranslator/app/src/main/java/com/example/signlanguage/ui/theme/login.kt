package com.example.signlanguage.ui.login

import android.net.Uri
import android.view.ViewGroup
import android.webkit.CookieManager
import android.webkit.JavascriptInterface
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebStorage
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.signlanguage.data.model.KakaoCallbackResponse
import com.example.signlanguage.ui.theme.LocalUIScale
import com.example.signlanguage.ui.viewmodel.AuthState
import com.example.signlanguage.ui.viewmodel.AuthViewModel
import com.google.gson.Gson

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LoginScreen(
    onBackClick: () -> Unit = {},
    onKakaoLoginClick: () -> Unit = {},
    onGuestModeClick: () -> Unit = {}
) {
    val scale = LocalUIScale.current
    val context = LocalContext.current
    val authViewModel: AuthViewModel = viewModel()
    val authState by authViewModel.authState.collectAsState()

    var showWebView by remember { mutableStateOf(false) }
    var authUrl by remember { mutableStateOf("") }

    // ✅ 시연용: 카카오 자동로그인 방지(쿠키 제거 + prompt=login)
    val forceFreshKakaoLogin = true

    // 로그인 URL 받기
    LaunchedEffect(Unit) {
        authViewModel.requestKakaoAuthUrl()
    }

    // 상태 관찰
    LaunchedEffect(authState) {
        when (val state = authState) {
            is AuthState.AuthUrlReady -> {
                authUrl = state.authUrl
                showWebView = true
            }
            is AuthState.Success -> {
                Toast.makeText(context, "로그인 성공!", Toast.LENGTH_SHORT).show()
                showWebView = false
                onBackClick()
            }
            is AuthState.Error -> {
                Toast.makeText(context, state.message, Toast.LENGTH_LONG).show()
                showWebView = false
            }
            else -> {}
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("로그인", fontSize = scale.sp(24), fontWeight = FontWeight.Bold) },
                navigationIcon = {
                    IconButton(onClick = {
                        showWebView = false
                        onBackClick()
                    }) {
                        Icon(
                            imageVector = Icons.Default.ArrowBack,
                            contentDescription = "뒤로가기",
                            tint = Color.White,
                            modifier = Modifier.size(scale.dp(32))
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color(0xFF5C6BC0)
                )
            )
        }
    ) { paddingValues ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
        ) {
            if (showWebView && authUrl.isNotEmpty()) {
                KakaoWebView(
                    authUrl = authUrl,
                    forceFreshLogin = forceFreshKakaoLogin,
                    onLoginSuccess = { callbackResponse ->
                        authViewModel.handleKakaoCallback(callbackResponse)
                        showWebView = false
                    },
                    onLoginError = { error ->
                        Toast.makeText(context, "로그인 실패: $error", Toast.LENGTH_LONG).show()
                        showWebView = false
                    }
                )
            } else {
                // 로딩 또는 에러 상태
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(scale.dp(32)),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center
                ) {
                    when (authState) {
                        is AuthState.Loading -> {
                            CircularProgressIndicator(
                                modifier = Modifier.size(scale.dp(64)),
                                color = Color(0xFF5C6BC0),
                                strokeWidth = scale.dp(6)
                            )
                            Spacer(modifier = Modifier.height(scale.dp(24)))
                            Text(
                                text = "로그인 준비 중...",
                                fontSize = scale.sp(22),
                                color = Color.Gray
                            )
                        }
                        is AuthState.Error -> {
                            Text(
                                text = "로그인 준비 실패",
                                fontSize = scale.sp(24),
                                color = Color.Red,
                                fontWeight = FontWeight.Bold
                            )
                            Spacer(modifier = Modifier.height(scale.dp(16)))
                            Button(
                                onClick = { authViewModel.requestKakaoAuthUrl() },
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = Color(0xFF5C6BC0)
                                )
                            ) {
                                Text("다시 시도", fontSize = scale.sp(20))
                            }

                            Spacer(modifier = Modifier.height(scale.dp(16)))

                            // ✅ 시연용: 쿠키 싹 지우고 다시 시도 버튼
                            OutlinedButton(
                                onClick = {
                                    clearWebViewSession()
                                    authViewModel.requestKakaoAuthUrl()
                                }
                            ) {
                                Text("다른 계정으로 로그인(세션 초기화)", fontSize = scale.sp(18))
                            }
                        }
                        else -> {
                            CircularProgressIndicator(
                                modifier = Modifier.size(scale.dp(64)),
                                color = Color(0xFF5C6BC0)
                            )
                        }
                    }
                }
            }
        }
    }
}

/**
 * ✅ WebView/카카오 자동로그인 방지 핵심:
 * - 쿠키/세션 쿠키 제거
 * - WebStorage(LocalStorage 등) 제거
 */
private fun clearWebViewSession() {
    try {
        val cm = CookieManager.getInstance()
        cm.removeAllCookies(null)
        cm.removeSessionCookies(null)
        cm.flush()
    } catch (_: Exception) {}

    try {
        WebStorage.getInstance().deleteAllData()
    } catch (_: Exception) {}
}

/**
 * ✅ 카카오 로그인 URL에 prompt=login 강제(가능하면 자동로그인 방지에 도움)
 */
private fun forcePromptLogin(url: String): String {
    return try {
        val u = Uri.parse(url)
        val qp = u.queryParameterNames
        if (qp.contains("prompt")) return url

        val newUri = u.buildUpon()
            .appendQueryParameter("prompt", "login")
            .build()

        newUri.toString()
    } catch (_: Exception) {
        url
    }
}

@Composable
fun KakaoWebView(
    authUrl: String,
    forceFreshLogin: Boolean,
    onLoginSuccess: (KakaoCallbackResponse) -> Unit,
    onLoginError: (String) -> Unit
) {
    val gson = remember { Gson() }

    AndroidView(
        factory = { ctx ->
            WebView(ctx).apply {
                layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT
                )

                // ✅ 시연용: WebView 열릴 때마다 세션 초기화
                if (forceFreshLogin) {
                    clearWebViewSession()
                    clearCache(true)
                    clearHistory()
                }

                // ✅ (필수) 쿠키 허용: 카카오 로그인은 쿠키 막히면 자주 실패
                val cookieManager = CookieManager.getInstance()
                cookieManager.setAcceptCookie(true)
                CookieManager.getInstance().setAcceptThirdPartyCookies(this, true)

                settings.apply {
                    javaScriptEnabled = true
                    domStorageEnabled = true
                    databaseEnabled = true

                    setSupportZoom(true)
                    builtInZoomControls = false

                    useWideViewPort = true
                    loadWithOverviewMode = true

                    allowFileAccess = false
                    allowContentAccess = false

                    // ✅ 시연용: 캐시 최소화(자동 로그인/이상 동작 감소)
                    cacheMode = WebSettings.LOAD_NO_CACHE

                    // ✅ https(카카오) -> http(우리 서버 redirect_uri) 이동 허용
                    mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
                }

                // LTR 강제
                layoutDirection = android.view.View.LAYOUT_DIRECTION_LTR

                addJavascriptInterface(object {
                    @JavascriptInterface
                    fun handleCallback(json: String) {
                        try {
                            val response = gson.fromJson(json, KakaoCallbackResponse::class.java)
                            onLoginSuccess(response)
                        } catch (e: Exception) {
                            onLoginError("응답 처리 실패: ${e.message}")
                        }
                    }
                }, "Android")

                webViewClient = object : WebViewClient() {

                    override fun shouldOverrideUrlLoading(
                        view: WebView?,
                        request: WebResourceRequest?
                    ): Boolean {
                        val url = request?.url?.toString() ?: return false

                        // ✅ 콜백 URL로 들어갈 때 code 유무 체크
                        if (url.contains("/api/v1/auth/kakao/callback")) {
                            val code = Uri.parse(url).getQueryParameter("code")
                            if (code.isNullOrEmpty()) {
                                onLoginError("콜백에 code가 없습니다. (redirect_uri/카카오 설정 확인)")
                                return true
                            }
                        }
                        return false
                    }

                    override fun onPageFinished(view: WebView?, url: String?) {
                        super.onPageFinished(view, url)

                        // (선택) 텍스트 방향 CSS 주입
                        view?.evaluateJavascript(
                            """
                            (function() {
                                var style = document.createElement('style');
                                style.innerHTML = `
                                    * { direction: ltr !important; text-align: left !important; }
                                    input, textarea { direction: ltr !important; text-align: left !important; unicode-bidi: embed !important; }
                                    body, html { direction: ltr !important; }
                                `;
                                document.head.appendChild(style);
                                return 'text_direction_fixed';
                            })();
                            """.trimIndent()
                        ) { _ -> }

                        // ✅ 콜백 URL이면 서버가 반환한 JSON을 파싱
                        if (url?.contains("/api/v1/auth/kakao/callback") == true) {
                            view?.evaluateJavascript(
                                """
                                (function() {
                                  try {
                                    var text = "";
                                    if (document.body) {
                                      text = document.body.innerText || document.body.textContent || "";
                                    }
                                    if (!text || text.trim().length === 0) {
                                      var pre = document.querySelector('pre');
                                      if (pre) text = pre.innerText || pre.textContent || "";
                                    }
                                    if (!text || text.trim().length === 0) {
                                      text = document.documentElement ? (document.documentElement.innerText || document.documentElement.textContent || "") : "";
                                    }

                                    var jsonStart = text.indexOf('{');
                                    var jsonEnd = text.lastIndexOf('}') + 1;
                                    if (jsonStart >= 0 && jsonEnd > jsonStart) {
                                      var json = text.substring(jsonStart, jsonEnd).trim();
                                      Android.handleCallback(json);
                                      return 'success';
                                    }
                                    return 'no_json:' + (text ? text.substring(0, 120) : 'empty');
                                  } catch(e) {
                                    return 'error:' + e.message;
                                  }
                                })();
                                """.trimIndent()
                            ) { result ->
                                val r = result?.replace("\"", "") ?: ""
                                if (r.startsWith("error") || r.startsWith("no_json")) {
                                    onLoginError("콜백 응답 파싱 실패 ($r)")
                                }
                            }
                        }
                    }

                    override fun onReceivedError(
                        view: WebView?,
                        request: WebResourceRequest?,
                        error: WebResourceError?
                    ) {
                        super.onReceivedError(view, request, error)
                        onLoginError("페이지 로딩 실패: ${error?.description}")
                    }
                }

                // ✅ prompt=login 강제
                val finalUrl = if (forceFreshLogin) forcePromptLogin(authUrl) else authUrl
                loadUrl(finalUrl)
            }
        },
        modifier = Modifier.fillMaxSize()
    )
}
