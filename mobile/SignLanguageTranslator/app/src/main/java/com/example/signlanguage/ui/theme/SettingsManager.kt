package com.example.signlanguage.data.local

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.settingsDataStore: DataStore<Preferences> by preferencesDataStore(name = "settings")

class SettingsManager(private val context: Context) {

    companion object {
        private val FONT_SCALE = floatPreferencesKey("font_scale")
        private val NOTIFICATION_ENABLED = booleanPreferencesKey("notification_enabled")
        private val SOUND_ENABLED = booleanPreferencesKey("sound_enabled")
        private val VIBRATION_ENABLED = booleanPreferencesKey("vibration_enabled")
    }

    /**
     * 폰트 크기 저장
     */
    suspend fun saveFontScale(scale: Float) {
        context.settingsDataStore.edit { preferences ->
            preferences[FONT_SCALE] = scale
        }
    }

    /**
     * 폰트 크기 가져오기
     */
    val fontScale: Flow<Float> = context.settingsDataStore.data.map { preferences ->
        preferences[FONT_SCALE] ?: 1.0f
    }

    /**
     * 알림 설정 저장
     */
    suspend fun saveNotificationEnabled(enabled: Boolean) {
        context.settingsDataStore.edit { preferences ->
            preferences[NOTIFICATION_ENABLED] = enabled
        }
    }

    /**
     * 알림 설정 가져오기
     */
    val notificationEnabled: Flow<Boolean> = context.settingsDataStore.data.map { preferences ->
        preferences[NOTIFICATION_ENABLED] ?: true
    }

    /**
     * 소리 설정 저장
     */
    suspend fun saveSoundEnabled(enabled: Boolean) {
        context.settingsDataStore.edit { preferences ->
            preferences[SOUND_ENABLED] = enabled
        }
    }

    /**
     * 소리 설정 가져오기
     */
    val soundEnabled: Flow<Boolean> = context.settingsDataStore.data.map { preferences ->
        preferences[SOUND_ENABLED] ?: true
    }

    /**
     * 진동 설정 저장
     */
    suspend fun saveVibrationEnabled(enabled: Boolean) {
        context.settingsDataStore.edit { preferences ->
            preferences[VIBRATION_ENABLED] = enabled
        }
    }

    /**
     * 진동 설정 가져오기
     */
    val vibrationEnabled: Flow<Boolean> = context.settingsDataStore.data.map { preferences ->
        preferences[VIBRATION_ENABLED] ?: false
    }
}