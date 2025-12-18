package com.example.signlanguage

import android.content.Intent
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.example.signlanguage.data.local.SettingsManager
import com.example.signlanguage.ui.login.LoginScreen
import com.example.signlanguage.ui.translator.TranslatorScreen
import com.example.signlanguage.ui.profile.ProfileScreen
import com.example.signlanguage.ui.settings.SettingsScreen
import com.example.signlanguage.ui.guide.GuideScreen
import com.example.signlanguage.ui.theme.SignLanguageTheme
import com.example.signlanguage.ui.theme.ProvideUIScale
import com.example.signlanguage.ui.viewmodel.AuthViewModel

class MainActivity : ComponentActivity() {

    private lateinit var settingsManager: SettingsManager

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        settingsManager = SettingsManager(applicationContext)

        setContent {
            // 폰트 스케일 상태 관찰
            val fontScale by settingsManager.fontScale.collectAsState(initial = 1.0f)

            SignLanguageTheme {
                ProvideUIScale(fontScale = fontScale) {
                    Surface(
                        modifier = Modifier.fillMaxSize(),
                        color = MaterialTheme.colorScheme.background
                    ) {
                        val navController = rememberNavController()
                        val authViewModel: AuthViewModel = viewModel()

                        // 카카오 로그인 콜백 처리
                        LaunchedEffect(Unit) {
                            intent?.data?.let { uri ->
                                if (uri.toString().contains("kakao")) {
                                    val code = uri.getQueryParameter("code")
                                    val error = uri.getQueryParameter("error")

                                    if (code != null) {
                                        Toast.makeText(
                                            this@MainActivity,
                                            "로그인 처리 중...",
                                            Toast.LENGTH_SHORT
                                        ).show()
                                    } else if (error != null) {
                                        Toast.makeText(
                                            this@MainActivity,
                                            "로그인 실패: $error",
                                            Toast.LENGTH_SHORT
                                        ).show()
                                    }
                                }
                            }
                        }

                        // 네비게이션 설정
                        NavHost(
                            navController = navController,
                            startDestination = "translator"
                        ) {
                            // 메인 번역 화면
                            composable("translator") {
                                TranslatorScreen(
                                    onNavigateToProfile = {
                                        navController.navigate("profile") {
                                            launchSingleTop = true
                                        }
                                    },
                                    onNavigateToLogin = {
                                        navController.navigate("login") {
                                            launchSingleTop = true
                                        }
                                    },
                                    onNavigateToSettings = {
                                        navController.navigate("settings") {
                                            launchSingleTop = true
                                        }
                                    },
                                    onNavigateToGuide = {
                                        navController.navigate("guide") {
                                            launchSingleTop = true
                                        }
                                    }
                                )
                            }

                            // 로그인 화면
                            composable("login") {
                                LoginScreen(
                                    onBackClick = {
                                        if (!navController.popBackStack()) {
                                            navController.navigate("translator") {
                                                popUpTo("translator") { inclusive = true }
                                            }
                                        }
                                    },
                                    onKakaoLoginClick = {
                                        // WebView 방식이므로 별도 처리 불필요
                                    },
                                    onGuestModeClick = {
                                        navController.navigate("translator") {
                                            popUpTo("translator") { inclusive = true }
                                        }
                                    }
                                )
                            }

                            // 프로필 화면
                            composable("profile") {
                                ProfileScreen(
                                    onBackClick = {
                                        if (!navController.popBackStack()) {
                                            navController.navigate("translator") {
                                                popUpTo("translator") { inclusive = true }
                                            }
                                        }
                                    },
                                    onNavigateToLogin = {
                                        navController.navigate("login") {
                                            launchSingleTop = true
                                        }
                                    }
                                )
                            }

                            // 설정 화면
                            composable("settings") {
                                SettingsScreen(
                                    settingsManager = settingsManager,
                                    onBackClick = {
                                        if (!navController.popBackStack()) {
                                            navController.navigate("translator") {
                                                popUpTo("translator") { inclusive = true }
                                            }
                                        }
                                    }
                                )
                            }

                            // 가이드 화면
                            composable("guide") {
                                GuideScreen(
                                    onBackClick = {
                                        if (!navController.popBackStack()) {
                                            navController.navigate("translator") {
                                                popUpTo("translator") { inclusive = true }
                                            }
                                        }
                                    }
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
    }
}