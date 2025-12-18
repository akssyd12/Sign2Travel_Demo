package com.example.signlanguage.ui.theme

import android.app.Activity
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.remember
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat

// ============================================
// UI Scale System
// ============================================

/**
 * UI 스케일을 위한 데이터 클래스
 * 폰트 크기 배율에 따라 dp와 sp를 자동으로 조정합니다.
 */
data class ScaledDimensions(
    private val fontScale: Float
) {
    fun dp(value: Int): Dp = (value * fontScale).dp
    fun dp(value: Float): Dp = (value * fontScale).dp
    fun sp(value: Int): TextUnit = (value * fontScale).sp
    fun sp(value: Float): TextUnit = (value * fontScale).sp
}

/**
 * 전역 UI 스케일 제공
 */
val LocalUIScale = compositionLocalOf { ScaledDimensions(1.0f) }

/**
 * UI 스케일 프로바이더
 *
 * @param fontScale 폰트 크기 배율 (0.8 ~ 1.3)
 * @param content Composable 콘텐츠
 */
@Composable
fun ProvideUIScale(
    fontScale: Float = 1.0f,
    content: @Composable () -> Unit
) {
    val scaledDimensions = remember(fontScale) {
        ScaledDimensions(fontScale)
    }

    CompositionLocalProvider(
        LocalUIScale provides scaledDimensions,
        content = content
    )
}

// ============================================
// Color Schemes
// ============================================

private val DarkColorScheme = darkColorScheme(
    primary = Color(0xFF2196F3),
    secondary = Color(0xFF03DAC5),
    tertiary = Color(0xFF3700B3),
    background = Color(0xFF121212),
    surface = Color(0xFF121212),
    onPrimary = Color.White,
    onSecondary = Color.Black,
    onTertiary = Color.White,
    onBackground = Color.White,
    onSurface = Color.White,
)

private val LightColorScheme = lightColorScheme(
    primary = Color(0xFF2196F3),
    secondary = Color(0xFF03DAC5),
    tertiary = Color(0xFF3700B3),
    background = Color.White,
    surface = Color.White,
    onPrimary = Color.White,
    onSecondary = Color.Black,
    onTertiary = Color.White,
    onBackground = Color.Black,
    onSurface = Color.Black,
)

// ============================================
// Theme
// ============================================

@Composable
fun SignLanguageTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit
) {
    val colorScheme = when {
        darkTheme -> DarkColorScheme
        else -> LightColorScheme
    }

    val view = LocalView.current
    if (!view.isInEditMode) {
        SideEffect {
            val window = (view.context as Activity).window
            window.statusBarColor = colorScheme.primary.toArgb()
            WindowCompat.getInsetsController(window, view).isAppearanceLightStatusBars = darkTheme
        }
    }

    MaterialTheme(
        colorScheme = colorScheme,
        content = content
    )
}