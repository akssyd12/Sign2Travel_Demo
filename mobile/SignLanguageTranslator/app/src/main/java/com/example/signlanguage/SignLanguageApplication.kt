package com.example.signlanguage

import android.app.Application

/**
 * Application 클래스
 *
 * 이전에는 KakaoSdk.init()이 필요했지만,
 * 서버 기반 카카오 로그인으로 변경되어 더 이상 필요 없습니다.
 */
class SignLanguageApplication : Application() {

    override fun onCreate() {
        super.onCreate()
        // 필요한 초기화 작업이 있으면 여기에 추가
    }
}