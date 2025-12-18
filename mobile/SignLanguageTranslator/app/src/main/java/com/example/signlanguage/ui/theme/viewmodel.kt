package com.example.signlanguage.ui.viewmodel

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.signlanguage.data.model.KakaoCallbackResponse
import com.example.signlanguage.data.repository.ApiResult
import com.example.signlanguage.data.repository.AuthRepository
import com.example.signlanguage.data.repository.TranslateRepository
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.io.File

// ==================== 인증 ViewModel ====================

sealed class AuthState {
    object Idle : AuthState()
    object Loading : AuthState()
    data class AuthUrlReady(val authUrl: String) : AuthState()
    data class Success(val userName: String) : AuthState()
    data class Error(val message: String) : AuthState()
    object LoggedOut : AuthState()
}

class AuthViewModel(application: Application) : AndroidViewModel(application) {
    private val authRepository = AuthRepository(application)

    private val _authState = MutableStateFlow<AuthState>(AuthState.Idle)
    val authState: StateFlow<AuthState> = _authState.asStateFlow()

    private val _isLoggedIn = MutableStateFlow(false)
    val isLoggedIn: StateFlow<Boolean> = _isLoggedIn.asStateFlow()

    init {
        checkLoginStatus()
    }

    private fun checkLoginStatus() {
        viewModelScope.launch {
            authRepository.isLoggedIn().collect { loggedIn ->
                _isLoggedIn.value = loggedIn
            }
        }
    }

    fun requestKakaoAuthUrl() {
        viewModelScope.launch {
            _authState.value = AuthState.Loading

            when (val result = authRepository.getKakaoAuthUrl()) {
                is ApiResult.Success -> _authState.value = AuthState.AuthUrlReady(result.data)
                is ApiResult.Error -> _authState.value = AuthState.Error(result.message)
                else -> _authState.value = AuthState.Error("인증 URL 요청 실패")
            }
        }
    }

    fun handleKakaoCallback(callbackResponse: KakaoCallbackResponse) {
        viewModelScope.launch {
            authRepository.saveKakaoUserInfo(callbackResponse)
            _authState.value = AuthState.Success(callbackResponse.profileNickname)
            _isLoggedIn.value = true
        }
    }

    fun logout() {
        viewModelScope.launch {
            authRepository.logout()
            _authState.value = AuthState.LoggedOut
            _isLoggedIn.value = false
        }
    }

    fun resetState() {
        _authState.value = AuthState.Idle
    }

    fun getUserNickname() = authRepository.getUserNickname()
}

// ==================== 번역 ViewModel ====================

sealed class TranslationState {
    object Idle : TranslationState()
    object Loading : TranslationState()
    data class EngToKslSuccess(
        val videoUrl: String,
        val koreanText: String
    ) : TranslationState()

    data class KslToEngSuccess(
        val englishText: String,
        val koreanText: String,
        val confidence: Float
    ) : TranslationState()

    data class Error(val message: String) : TranslationState()
}

class TranslatorViewModel(application: Application) : AndroidViewModel(application) {
    private val translateRepository = TranslateRepository()

    private val _translationState = MutableStateFlow<TranslationState>(TranslationState.Idle)
    val translationState: StateFlow<TranslationState> = _translationState.asStateFlow()

    fun translateEngToKsl(text: String) {
        viewModelScope.launch {
            _translationState.value = TranslationState.Loading

            when (val result = translateRepository.translateEngToKsl(text)) {
                is ApiResult.Success -> {
                    _translationState.value = TranslationState.EngToKslSuccess(
                        videoUrl = result.data.videoUrl,
                        koreanText = result.data.koreanIntermediate
                    )
                }
                is ApiResult.Error -> _translationState.value = TranslationState.Error(result.message)
                else -> _translationState.value = TranslationState.Error("번역 실패")
            }
        }
    }

    fun translateKslVideoToEng(videoFile: File, sessionId: String) {
        viewModelScope.launch {
            _translationState.value = TranslationState.Loading

            when (val result = translateRepository.translateKslVideoToEng(videoFile, sessionId)) {
                is ApiResult.Success -> {
                    // ✅ nullable 방어 (모델이 String?/Double? 이더라도 UI는 안전)
                    val eng = result.data.englishText ?: ""
                    val kor = result.data.koreanText ?: ""
                    val conf = (result.data.confidence ?: 0.0).toFloat()

                    _translationState.value = TranslationState.KslToEngSuccess(
                        englishText = eng,
                        koreanText = kor,
                        confidence = conf
                    )
                }
                is ApiResult.Error -> _translationState.value = TranslationState.Error(result.message)
                else -> _translationState.value = TranslationState.Error("번역 실패")
            }
        }
    }

    fun resetState() {
        _translationState.value = TranslationState.Idle
    }
}
