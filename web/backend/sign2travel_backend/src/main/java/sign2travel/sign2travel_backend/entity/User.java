package sign2travel.sign2travel_backend.entity;

import jakarta.persistence.*;

@Entity
@Table(name = "users")  // user 는 예약어라 users로
public class User extends BaseTimeEntity {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    // 나중에 닉네임, 언어 설정 등 붙일 수 있음
    @Column(name = "nickname", length = 50)
    private String nickname;

    protected User() {
        // JPA 기본 생성자
    }

    public User(String nickname) {
        this.nickname = nickname;
    }

    public Long getId() {
        return id;
    }

    public String getNickname() {
        return nickname;
    }

    public void setNickname(String nickname) {
        this.nickname = nickname;
    }
}
