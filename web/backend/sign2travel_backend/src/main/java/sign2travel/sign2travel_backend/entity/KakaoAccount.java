package sign2travel.sign2travel_backend.entity;

import jakarta.persistence.*;

@Entity
@Table(
    name = "kakao_account",
    uniqueConstraints = {
        @UniqueConstraint(name = "uk_kakao_account_kakao_id", columnNames = "kakao_id")
    }
)
public class KakaoAccount extends BaseTimeEntity {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    // 카카오에서 내려주는 고유 ID
    @Column(name = "kakao_id", nullable = false)
    private Long kakaoId;

    @Column(name = "email", length = 100)
    private String email;

    @Column(name = "profile_nickname", length = 100)
    private String profileNickname;

    @OneToOne(fetch = FetchType.LAZY)
    @JoinColumn(name = "user_id", nullable = false)
    private User user;

    protected KakaoAccount() {
    }

    public KakaoAccount(User user, Long kakaoId, String email, String profileNickname) {
        this.user = user;
        this.kakaoId = kakaoId;
        this.email = email;
        this.profileNickname = profileNickname;
    }

    public Long getId() {
        return id;
    }

    public Long getKakaoId() {
        return kakaoId;
    }

    public void setKakaoId(Long kakaoId) {
        this.kakaoId = kakaoId;
    }

    public String getEmail() {
        return email;
    }

    public void setEmail(String email) {
        this.email = email;
    }

    public String getProfileNickname() {
        return profileNickname;
    }

    public void setProfileNickname(String profileNickname) {
        this.profileNickname = profileNickname;
    }

    public User getUser() {
        return user;
    }

    public void setUser(User user) {
        this.user = user;
    }
}
